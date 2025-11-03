import os
import sys
import time
import queue
import threading
import tempfile
import subprocess
import json
from contextlib import contextmanager
from pathlib import Path

import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
import google.generativeai as genai


# =========================================================
#  CONFIGURATION
# =========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TRANSCRIPTION_INSTRUCTION = (
    "Please transcribe this audio recording. Return only the transcribed text, nothing else. "
    "If you cannot hear anything, return the word 'silence'."
)

if not GEMINI_API_KEY:
    print("❌ ERROR: GEMINI_API_KEY is not set in your environment or .env file.", file=sys.stderr)
    sys.exit(1)

genai.configure(api_key=GEMINI_API_KEY)

# Initialize the primary model
try:
    gemini_model = genai.GenerativeModel(MODEL)
    print(f"✅ Loaded model: {MODEL}")
except Exception as e:
    print(f"⚠️ Failed to load model {MODEL}: {e}. Trying fallback models...", file=sys.stderr)
    # Try gemini-2.0-flash-exp as first fallback
    try:
        gemini_model = genai.GenerativeModel("gemini-2.0-flash-exp")
        print(f"✅ Using fallback model: gemini-2.0-flash-exp")
    except Exception:
        # Last resort: try gemini-1.5-pro
        try:
            gemini_model = genai.GenerativeModel("gemini-1.5-pro")
            print(f"✅ Using fallback model: gemini-1.5-pro")
        except Exception as fallback_error:
            print(f"❌ All models failed. Last error: {fallback_error}", file=sys.stderr)
            raise


# =========================================================
#  UTILITIES
# =========================================================

def say(text: str) -> None:
    """Speak text using macOS 'say' command."""
    if not text:
        return
    try:
        subprocess.run(["say", text], check=False)
    except FileNotFoundError:
        print(f"(TTS unavailable) Assistant: {text}")


@contextmanager
def record_wav(sample_rate: int = 16000, channels: int = 1):
    """Record audio until Enter is pressed again."""
    audio_q = queue.Queue()
    stop_flag = threading.Event()
    frames = []

    def audio_callback(indata, frames_count, time_info, status):  # noqa: ARG001
        if status:
            print(f"⚠️ Audio status: {status}", file=sys.stderr)
        audio_q.put(indata.copy())

    def reader_loop():
        while not stop_flag.is_set():
            try:
                chunk = audio_q.get(timeout=0.1)
                frames.append(chunk)
            except queue.Empty:
                continue

    with sd.InputStream(samplerate=sample_rate, channels=channels, dtype="float32", callback=audio_callback):
        reader = threading.Thread(target=reader_loop, daemon=True)
        reader.start()

        class Controller:
            def stop(self):
                stop_flag.set()

        yield Controller()
        stop_flag.set()
        reader.join(timeout=1.0)

        import numpy as np
        if not frames:
            frames.append(np.zeros((int(sample_rate * 0.25), channels), dtype="float32"))

        arr = np.concatenate(frames, axis=0)
        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with sf.SoundFile(tmp_path, mode="w", samplerate=sample_rate, channels=channels, subtype="PCM_16") as f:
            f.write(arr)
        record_wav.last_path = tmp_path  # type: ignore


# =========================================================
#  TRANSCRIPTION
# =========================================================

def transcribe(path: str) -> str:
    """Upload audio to Gemini and transcribe it."""
    file = None
    try:
        if not os.path.exists(path):
            print(f"❌ File not found: {path}", file=sys.stderr)
            return ""

        file_size = os.path.getsize(path)
        if file_size == 0:
            print("⚠️ Audio file is empty.", file=sys.stderr)
            return ""

        print(f"📤 Uploading audio file ({file_size} bytes)...", end="", flush=True)
        file = genai.upload_file(path, mime_type="audio/wav")
        print(" done.")

        print("⏳ Waiting for file to process...", end="", flush=True)
        waited = 0
        while file.state.name == "PROCESSING":
            time.sleep(0.5)
            print(".", end="", flush=True)
            waited += 0.5
            if waited > 60:
                raise TimeoutError("File processing timed out.")
            file = genai.get_file(file.name)
        print()

        if file.state.name == "FAILED":
            raise RuntimeError(f"File processing failed: {file.state.name}")

        print(f"✅ File processed. State: {file.state.name}")
        print("🧠 Generating transcription...", end="", flush=True)

        try:
            resp = gemini_model.generate_content([file, TRANSCRIPTION_INSTRUCTION])
        except Exception as model_error:
            error_str = str(model_error).lower()
            print(f"\n⚠️ Model error: {model_error}", file=sys.stderr)
            
            # Try gemini-2.0-flash-exp as first fallback
            try:
                print("🔁 Trying fallback model (gemini-2.0-flash-exp)...", file=sys.stderr)
                fallback_model = genai.GenerativeModel("gemini-2.0-flash-exp")
                resp = fallback_model.generate_content([file, TRANSCRIPTION_INSTRUCTION])
            except Exception:
                # Try gemini-1.5-pro as last resort
                try:
                    print("🔁 Trying fallback model (gemini-1.5-pro)...", file=sys.stderr)
                    fallback_model = genai.GenerativeModel("gemini-1.5-pro")
                    resp = fallback_model.generate_content([file, TRANSCRIPTION_INSTRUCTION])
                except Exception as final_error:
                    print(f"❌ All fallback models failed: {final_error}", file=sys.stderr)
                    raise model_error

        text = getattr(resp, "text", "").strip()
        print(" done.")

        if not text:
            print("⚠️ Received empty transcription response.", file=sys.stderr)

        # Cleanup uploaded file
        try:
            genai.delete_file(file.name)
        except Exception:
            pass

        return text

    except Exception as e:
        print(f"\n❌ Transcription failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return ""
    finally:
        if file:
            try:
                genai.delete_file(file.name)
            except Exception:
                pass


# =========================================================
#  CHAT
# =========================================================

def chat(messages):
    """Maintain a conversation with Gemini."""
    try:
        system_prompt = ""
        conversation_history = []

        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                system_prompt = content
            elif role == "assistant":
                conversation_history.append({"role": "model", "parts": [content]})
            else:
                conversation_history.append({"role": "user", "parts": [content]})

        if conversation_history and conversation_history[-1]["role"] == "user":
            current_user_message = conversation_history[-1]["parts"][0]
            history = conversation_history[:-1]
        else:
            current_user_message = ""
            history = conversation_history

        chat_session = gemini_model.start_chat(history=history)
        prompt = f"{system_prompt}\n\n{current_user_message}" if system_prompt else current_user_message
        resp = chat_session.send_message(prompt)
        return (getattr(resp, "text", "") or "").strip()

    except Exception as e:
        print(f"❌ Chat failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return ""


# =========================================================
#  MEMORY MANAGEMENT
# =========================================================

MEMORY_FILE = Path("memory.json")


def load_conversation() -> list:
    """Load conversation history from memory.json if it exists."""
    if not MEMORY_FILE.exists():
        return [
            {"role": "system", "content": "You are a friendly, concise voice assistant. Speak in short, natural sentences suitable for TTS."}
        ]
    
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Ensure it's a list with at least a system message
            if isinstance(data, list) and len(data) > 0:
                # Check if system message exists, if not add it
                has_system = any(msg.get("role") == "system" for msg in data)
                if not has_system:
                    data.insert(0, {
                        "role": "system",
                        "content": "You are a friendly, concise voice assistant. Speak in short, natural sentences suitable for TTS."
                    })
                return data
            else:
                # Invalid format, return default
                return [
                    {"role": "system", "content": "You are a friendly, concise voice assistant. Speak in short, natural sentences suitable for TTS."}
                ]
    except (json.JSONDecodeError, IOError) as e:
        print(f"⚠️ Could not load memory.json: {e}. Starting fresh conversation.", file=sys.stderr)
        return [
            {"role": "system", "content": "You are a friendly, concise voice assistant. Speak in short, natural sentences suitable for TTS."}
        ]


def save_conversation(conversation: list) -> None:
    """Save conversation history to memory.json."""
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(conversation, f, indent=2, ensure_ascii=False)
    except IOError as e:
        print(f"⚠️ Could not save to memory.json: {e}", file=sys.stderr)


def clear_memory() -> None:
    """Clear conversation memory (delete memory.json)."""
    try:
        if MEMORY_FILE.exists():
            MEMORY_FILE.unlink()
            print("✅ Memory cleared.")
        else:
            print("ℹ️ No memory file to clear.")
    except Exception as e:
        print(f"⚠️ Could not clear memory: {e}", file=sys.stderr)


# =========================================================
#  MAIN PROGRAM LOOP
# =========================================================

def print_divider():
    print("\n" + "-" * 60 + "\n")


def main():
    print("🎙️  Python Terminal Voice Agent (macOS)\n")
    print("Instructions:\n- Press Enter to start recording, then press Enter again to stop.\n- Type 'q' then Enter to quit.\n- Type 'clear' then Enter to clear conversation memory.\n")

    # Load conversation history from memory
    conversation = load_conversation()
    
    if len(conversation) > 1:  # More than just system message
        print(f"📚 Loaded {len(conversation) - 1} previous conversation messages from memory.json\n")
    
    while True:
        user_input = input("Press Enter to speak (or 'q' to quit, 'clear' to reset memory): ").strip().lower()
        if user_input == "q":
            # Save conversation before quitting
            save_conversation(conversation)
            print("👋 Goodbye! Conversation saved to memory.json")
            break
        elif user_input == "clear":
            clear_memory()
            conversation = [
                {"role": "system", "content": "You are a friendly, concise voice assistant. Speak in short, natural sentences suitable for TTS."}
            ]
            print("🔄 Conversation reset. Starting fresh.\n")
            continue

        print("🎤 Recording... Press Enter again to stop.")
        with record_wav(sample_rate=16000, channels=1) as ctrl:
            input()
            ctrl.stop()

        wav_path = getattr(record_wav, "last_path", None)
        if not wav_path or not os.path.exists(wav_path):
            print("⚠️ No audio captured.")
            continue

        file_size = os.path.getsize(wav_path)
        print(f"💾 Audio saved: {wav_path} ({file_size} bytes)")
        if file_size < 1000:
            print("⚠️ Very small audio file — check your microphone input.")

        print("🧾 Transcribing...")
        text = transcribe(wav_path)

        # Delete temporary file unless debugging
        if os.getenv("KEEP_AUDIO_FILES", "").lower() != "true":
            try:
                os.remove(wav_path)
            except Exception:
                pass

        if not text or text.lower() == "silence":
            print("(Heard nothing or transcription empty)")
            continue

        print_divider()
        print(f"🗣️ You: {text}")
        conversation.append({"role": "user", "content": text})

        print("\n🤔 Thinking...")
        reply = chat(conversation)
        conversation.append({"role": "assistant", "content": reply})

        print("\n🤖 Assistant:", reply)
        print_divider()

        print("🗣️ Speaking reply...")
        say(reply)
        
        # Save conversation to memory after each exchange
        save_conversation(conversation)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Exiting.")
