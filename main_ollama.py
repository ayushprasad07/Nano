"""
Voice Agent using Ollama (Local LLM)
This allows you to train and customize your own local AI assistant.
"""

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
from datetime import datetime

import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
import requests
import getpass

# =========================================================
#  CONFIGURATION
# =========================================================

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")  # or llama3, mistral, phi, etc.
MEMORY_FILE = Path("memory.json")
TRAINING_FILE = Path("training_data.json")
TASKS_FILE = Path("tasks.json")


def get_runtime_password() -> str:
    """Prompt the user for a password (masked). If the user presses Enter with no input,
    fall back to the `AGENT_PASSWORD` environment variable loaded from the .env file.

    Returns the password string. If neither interactive input nor env var is provided,
    the function returns an empty string.
    """
    try:
        prompt = "Enter agent password (press Enter to use AGENT_PASSWORD from .env): "
        pw = getpass.getpass(prompt)
    except Exception:
        # If getpass fails for any reason, try to read env and return that
        return os.getenv("AGENT_PASSWORD", "")

    if pw:
        return pw

    # Fallback to environment variable
    return os.getenv("AGENT_PASSWORD", "")


def validate_password_or_exit(attempts: int = 3):
    """Prompt the user for the password up to `attempts` times and validate
    it against the AGENT_PASSWORD environment variable loaded from .env.

    If `AGENT_PASSWORD` is not set, the function will print an error and exit.
    On too many failed attempts, the function exits the program.
    """
    env_pw = os.getenv("AGENT_PASSWORD")
    if not env_pw:
        print("❌ AGENT_PASSWORD not set in environment (.env). Please set AGENT_PASSWORD and restart.", file=sys.stderr)
        sys.exit(1)

    for attempt in range(1, attempts + 1):
        try:
            entered = getpass.getpass("Enter agent password: ")
        except Exception:
            # Fallback to plain input if getpass fails
            entered = input("Enter agent password: ")

        if entered == env_pw:
            print("✅ Password accepted.")
            return True
        else:
            remaining = attempts - attempt
            print(f"❌ Incorrect password. {remaining} attempt(s) remaining.")

    print("❌ Too many failed password attempts. Exiting.", file=sys.stderr)
    sys.exit(1)

# =========================================================
#  OLLAMA CLIENT
# =========================================================

def check_ollama_connection():
    """Check if Ollama is running."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama connected. Available models: {[m.get('name') for m in models]}")
            return True
    except Exception as e:
        print(f"❌ Cannot connect to Ollama at {OLLAMA_BASE_URL}", file=sys.stderr)
        print(f"   Error: {e}", file=sys.stderr)
        print(f"   Make sure Ollama is running: ollama serve", file=sys.stderr)
        return False


def ollama_chat(messages, system_prompt="", training_examples=None):
    """Send messages to Ollama and get response."""
    # Convert messages to Ollama format
    conversation = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            # System messages should be added to system_prompt, not conversation
            system_prompt = content if not system_prompt else f"{system_prompt}\n\n{content}"
        elif role == "assistant":
            conversation.append({"role": "assistant", "content": content})
        elif role == "user":
            conversation.append({"role": "user", "content": content})
    
    # Inject training examples as few-shot prompts at the beginning of conversation
    # This is more effective than just putting them in the system prompt
    if training_examples and len(training_examples) > 0:
        # Always add examples as few-shot demonstrations before the actual conversation
        # This teaches the model how to respond
        few_shot_messages = []
        for example in training_examples[:5]:  # Use first 5 examples as few-shot (more examples = better training)
            user_text = example.get('user', '').strip()
            assistant_text = example.get('assistant', '').strip()
            if user_text and assistant_text:
                few_shot_messages.append({"role": "user", "content": user_text})
                few_shot_messages.append({"role": "assistant", "content": assistant_text})
        
        # Always prepend few-shot examples to the conversation
        # This way the model always sees how it should respond
        conversation = few_shot_messages + conversation
    
    # Prepare request - system prompt is critical, make sure it's included
    payload = {
        "model": OLLAMA_MODEL,
        "messages": conversation,
        "stream": False,
        "options": {
            "temperature": 0.3,  # Very low temperature for more consistent, training-based responses
            "top_p": 0.8,  # Lower top_p for more focused responses
            "repeat_penalty": 1.1,  # Penalize repetition
        }
    }
    
    # System prompt is essential for training data - always include it
    if system_prompt:
        payload["system"] = system_prompt
    else:
        # If no system prompt, at least add a basic one
        payload["system"] = "You are a helpful AI assistant."
    
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        return result.get("message", {}).get("content", "").strip()
    except requests.exceptions.RequestException as e:
        print(f"❌ Ollama request failed: {e}", file=sys.stderr)
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                print(f"   Error details: {error_detail}", file=sys.stderr)
            except Exception:
                pass
        return ""


def ollama_transcribe_audio(audio_path: str) -> str:
    """
    Transcribe audio using Ollama with audio support.
    Note: This requires Ollama with audio processing capabilities.
    For now, we'll use a workaround or fallback method.
    """
    # Option 1: Use whisper.cpp or similar if available
    # Option 2: Use a transcription service
    # Option 3: For now, return a placeholder
    
    # Check if we can use whisper via Ollama
    try:
        # Try to use Ollama with whisper model if available
        with open(audio_path, "rb") as f:
            files = {"file": f}
            data = {
                "model": "whisper",  # If you have whisper model in Ollama
            }
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                files=files,
                data=data,
                timeout=120
            )
            if response.status_code == 200:
                return response.json().get("response", "").strip()
    except Exception:
        pass
    
    # Fallback: Use local whisper or prompt user to install it
    print("⚠️ Audio transcription via Ollama not available.", file=sys.stderr)
    print("   Installing whisper.cpp or using alternative method...", file=sys.stderr)
    return ""


# =========================================================
#  TRAINING & CUSTOMIZATION
# =========================================================

def load_training_data() -> dict:
    """Load training data for customizing the assistant."""
    if not TRAINING_FILE.exists():
        return {
            "behavior": {
                "personality": "friendly, helpful, concise",
                "speaking_style": "conversational, natural",
                "response_length": "short",
            },
            "instructions": [],
            "examples": [],
            "rules": [],
        }
    
    try:
        with open(TRAINING_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Could not load training data: {e}", file=sys.stderr)
        return {
            "behavior": {
                "personality": "friendly, helpful, concise",
                "speaking_style": "conversational, natural",
                "response_length": "short",
            },
            "instructions": [],
            "examples": [],
            "rules": [],
        }


def save_training_data(training_data: dict):
    """Save training data."""
    try:
        with open(TRAINING_FILE, "w", encoding="utf-8") as f:
            json.dump(training_data, f, indent=2, ensure_ascii=False)
        print("✅ Training data saved.")
    except Exception as e:
        print(f"⚠️ Could not save training data: {e}", file=sys.stderr)


def build_system_prompt(training_data: dict) -> str:
    """Build system prompt from training data."""
    parts = []
    
    # Start with a very strong directive - this is critical
    parts.append("You are an AI assistant. CRITICAL: You MUST follow ALL guidelines below EXACTLY as specified.")
    parts.append("DO NOT make up information. DO NOT deviate from the instructions.")
    parts.append("")
    
    # Base personality - make this more prominent
    behavior = training_data.get("behavior", {})
    personality = behavior.get("personality", "friendly, helpful")
    style = behavior.get("speaking_style", "conversational")
    length = behavior.get("response_length", "short")
    
    parts.append(f"YOUR PERSONALITY: {personality}")
    parts.append(f"YOUR SPEAKING STYLE: {style}")
    parts.append(f"YOUR RESPONSE LENGTH: {length}")
    parts.append("")
    
    # Instructions - make them VERY prominent and forceful
    instructions = training_data.get("instructions", [])
    if instructions:
        parts.append("=== CRITICAL INSTRUCTIONS - MANDATORY - FOLLOW EXACTLY ===")
        for i, instruction in enumerate(instructions, 1):
            parts.append(f"{i}. {instruction}")
        parts.append("")
        parts.append("These instructions are ABSOLUTELY MANDATORY. You MUST follow them.")
        parts.append("If a question matches an instruction, use that instruction's answer format.")
        parts.append("")
    
    # Rules - make them prominent too
    rules = training_data.get("rules", [])
    if rules:
        parts.append("=== RULES - NEVER VIOLATE THESE ===")
        for i, rule in enumerate(rules, 1):
            parts.append(f"{i}. {rule}")
        parts.append("")
    
    # Important note about examples
    parts.append("IMPORTANT: Example conversations are provided in your conversation history.")
    parts.append("Use those examples as EXACT templates for how to respond.")
    parts.append("Match the style, tone, and content format shown in those examples.")
    parts.append("If a user asks a question similar to an example, respond in the same style as that example.")
    parts.append("")
    parts.append("Remember your tasks and context from previous conversations.")
    
    return "\n".join(parts)


def add_training_example(user_input: str, assistant_response: str):
    """Add a training example."""
    training_data = load_training_data()
    examples = training_data.get("examples", [])
    examples.append({
        "user": user_input,
        "assistant": assistant_response,
        "timestamp": datetime.now().isoformat()
    })
    training_data["examples"] = examples[-10:]  # Keep last 10 examples
    save_training_data(training_data)


def add_instruction(instruction: str):
    """Add a custom instruction."""
    training_data = load_training_data()
    instructions = training_data.get("instructions", [])
    instructions.append(instruction)
    training_data["instructions"] = instructions
    save_training_data(training_data)
    print(f"✅ Added instruction: {instruction}")


def add_rule(rule: str):
    """Add a custom rule."""
    training_data = load_training_data()
    rules = training_data.get("rules", [])
    rules.append(rule)
    training_data["rules"] = rules
    save_training_data(training_data)
    print(f"✅ Added rule: {rule}")


def update_personality(personality: str):
    """Update assistant personality."""
    training_data = load_training_data()
    training_data["behavior"]["personality"] = personality
    save_training_data(training_data)
    print(f"✅ Updated personality: {personality}")


# =========================================================
#  TASK MANAGEMENT
# =========================================================

def load_tasks() -> list:
    """Load remembered tasks."""
    if not TASKS_FILE.exists():
        return []
    
    try:
        with open(TASKS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

            # Support two common formats:
            # - a plain list of task dicts
            # - an object with metadata and a "tasks" list
            if isinstance(data, dict):
                tasks = data.get("tasks", [])
            elif isinstance(data, list):
                tasks = data
            else:
                # Unknown format
                return []

            current_tasks = []
            for t in tasks:
                try:
                    completed = bool(t.get("completed", False))
                    if not completed:
                        current_tasks.append(t)
                        continue

                    # If completed, only include if completed_at is within 7 days
                    completed_at = t.get("completed_at")
                    if not completed_at:
                        # No timestamp — keep the task (fail-safe)
                        current_tasks.append(t)
                        continue

                    try:
                        completed_dt = datetime.fromisoformat(completed_at)
                        if (datetime.now() - completed_dt).days < 7:
                            current_tasks.append(t)
                    except Exception:
                        # If timestamp parsing fails, include task to avoid accidental data loss
                        current_tasks.append(t)
                except Exception:
                    # Skip malformed task entries
                    continue

            return current_tasks
    except Exception as e:
        print(f"⚠️ Could not load tasks: {e}", file=sys.stderr)
        return []


def save_tasks(tasks: list):
    """Save tasks."""
    try:
        with open(TASKS_FILE, "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"⚠️ Could not save tasks: {e}", file=sys.stderr)


def add_task(task_description: str):
    """Add a new task."""
    tasks = load_tasks()
    tasks.append({
        "id": len(tasks) + 1,
        "description": task_description,
        "created_at": datetime.now().isoformat(),
        "completed": False,
    })
    save_tasks(tasks)
    print(f"✅ Task added: {task_description}")


def complete_task(task_id: int):
    """Mark a task as completed."""
    tasks = load_tasks()
    for task in tasks:
        if task.get("id") == task_id:
            task["completed"] = True
            task["completed_at"] = datetime.now().isoformat()
            save_tasks(tasks)
            print(f"✅ Task {task_id} completed: {task.get('description')}")
            return
    print(f"⚠️ Task {task_id} not found.")


def get_tasks_context() -> str:
    """Get formatted tasks for context."""
    tasks = load_tasks()
    active_tasks = [t for t in tasks if not t.get("completed", False)]
    
    if not active_tasks:
        return "No active tasks."
    
    context = "Active tasks:\n"
    for task in active_tasks:
        context += f"- [{task.get('id')}] {task.get('description')}\n"
    
    return context


# =========================================================
#  MEMORY MANAGEMENT
# =========================================================

def load_conversation() -> list:
    """Load conversation history from memory.json."""
    if not MEMORY_FILE.exists():
        return []
    
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Could not load memory: {e}", file=sys.stderr)
        return []


def save_conversation(conversation: list):
    """Save conversation to memory."""
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(conversation, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"⚠️ Could not save memory: {e}", file=sys.stderr)


def clear_memory():
    """Clear conversation memory."""
    try:
        if MEMORY_FILE.exists():
            MEMORY_FILE.unlink()
        print("✅ Memory cleared.")
    except Exception as e:
        print(f"⚠️ Could not clear memory: {e}", file=sys.stderr)


# =========================================================
#  UTILITIES
# =========================================================

def say(text: str):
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

    def audio_callback(indata, frames_count, time_info, status):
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
        record_wav.last_path = tmp_path


# =========================================================
#  TRANSCRIPTION (Using alternative method for now)
# =========================================================

def transcribe(path: str) -> str:
    """
    Transcribe audio file using available methods.
    Tries: openai-whisper (Python) > whisper-cli > manual input
    Automatically handles SSL issues.
    """
    if not os.path.exists(path):
        print(f"❌ Audio file not found: {path}", file=sys.stderr)
        return ""
    
    file_size = os.path.getsize(path)
    if file_size == 0:
        print("⚠️ Audio file is empty.", file=sys.stderr)
        return ""
    
    # Method 1: Try openai-whisper (Python library) with SSL handling
    try:
        import whisper
        import ssl
        import urllib.request
        
        print("   Using OpenAI Whisper...", end="", flush=True)
        
        # Pre-configure SSL to handle certificate issues
        # Set up SSL context that will handle certificate problems
        try:
            import certifi
            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except (ImportError, Exception):
            # Create SSL context that won't fail on certificate issues
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
        
        # Patch urllib to use our SSL context
        try:
            original_urlopen = urllib.request.urlopen
            original_ssl_context = ssl._create_default_https_context
            def patched_urlopen(*args, **kwargs):
                if 'context' not in kwargs:
                    kwargs['context'] = ssl_context
                return original_urlopen(*args, **kwargs)
            urllib.request.urlopen = patched_urlopen
            # Also patch the default HTTPS context
            ssl._create_default_https_context = lambda: ssl_context
        except Exception as patch_error:
            print(f"\n   SSL patch warning: {patch_error}", file=sys.stderr)
        
        # Set environment variables for SSL handling
        original_ssl_verify = os.environ.get('REQUESTS_CA_BUNDLE')
        original_curl_ca = os.environ.get('CURL_CA_BUNDLE')
        try:
            import certifi
            os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
            os.environ['CURL_CA_BUNDLE'] = certifi.where()
        except (ImportError, Exception):
            # Disable SSL verification if certifi not available
            os.environ['PYTHONHTTPSVERIFY'] = '0'
            os.environ.pop('REQUESTS_CA_BUNDLE', None)
        
        # Try to load model - use cached if available, download if needed
        model = None
        model_names = ["tiny", "base", "small"]
        last_error = None
        
        for model_name in model_names:
            try:
                print(f" (trying {model_name} model)...", end="", flush=True)
                # First try to load without downloading (if already cached)
                try:
                    model = whisper.load_model(model_name)
                    break
                except Exception:
                    # If loading fails, try with SSL disabled for download
                    print(f"\n   Downloading {model_name} model (SSL disabled)...", end="", flush=True)
                    ssl._create_default_https_context = ssl._create_unverified_context
                    model = whisper.load_model(model_name)
                    # Restore SSL after download
                    try:
                        import certifi
                        ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
                    except:
                        pass
                    break
            except Exception as model_error:
                last_error = model_error
                error_str = str(model_error).lower()
                if 'ssl' in error_str or 'certificate' in error_str or 'cert' in error_str or 'verify' in error_str:
                    print(f"\n   SSL/verify issue with {model_name}, trying next model...", end="", flush=True)
                    # Disable SSL verification and try again
                    try:
                        ssl._create_default_https_context = ssl._create_unverified_context
                        model = whisper.load_model(model_name)
                        break
                    except Exception:
                        continue
                else:
                    continue
        
        if model is None:
            raise Exception(f"Could not load any Whisper model. Last error: {last_error}")
        
        # Transcribe with error handling
        try:
            result = model.transcribe(path, language="en", fp16=False, verbose=False)
            text = result["text"].strip()
            if text:
                print(" done.")
                # Restore original SSL settings
                if original_ssl_verify:
                    os.environ['REQUESTS_CA_BUNDLE'] = original_ssl_verify
                else:
                    os.environ.pop('REQUESTS_CA_BUNDLE', None)
                if original_curl_ca:
                    os.environ['CURL_CA_BUNDLE'] = original_curl_ca
                else:
                    os.environ.pop('CURL_CA_BUNDLE', None)
                return text
            else:
                print(" (no text detected - audio may be silent)")
                return ""
        except Exception as transcribe_error:
            print(f"\n   Transcription error: {transcribe_error}", file=sys.stderr)
            raise
        
    except ImportError as import_err:
        # Whisper not installed
        print(f"\n   Whisper not installed: {import_err}", file=sys.stderr)
        pass
    except Exception as e:
        error_str = str(e).lower()
        error_msg = str(e)
        print(f"\n   Whisper error: {error_msg}", file=sys.stderr)
        
        # Final attempt with completely disabled SSL
        if 'ssl' in error_str or 'certificate' in error_str or 'cert' in error_str or 'verify' in error_str:
            print("   Attempting final fix with SSL completely disabled...", end="", flush=True)
            try:
                import ssl
                original_ssl = ssl._create_default_https_context
                ssl._create_default_https_context = ssl._create_unverified_context
                os.environ['PYTHONHTTPSVERIFY'] = '0'
                
                import whisper
                model = whisper.load_model("tiny")
                result = model.transcribe(path, language="en", fp16=False)
                text = result["text"].strip()
                
                # Restore SSL
                ssl._create_default_https_context = original_ssl
                os.environ.pop('PYTHONHTTPSVERIFY', None)
                
                if text:
                    print(" done (SSL bypassed).")
                    return text
            except Exception as final_error:
                print(f" failed: {final_error}", file=sys.stderr)
                pass
    
    # Method 2: Try whisper command line (if installed via brew or other)
    try:
        print("   Trying whisper CLI...", end="", flush=True)
        result = subprocess.run(
            ["whisper", path, "--language", "en", "--output_format", "txt"],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode == 0:
            # Read the transcript file
            txt_path = path.replace(".wav", ".txt")
            if os.path.exists(txt_path):
                with open(txt_path, "r") as f:
                    text = f.read().strip()
                    # Clean up the .txt file
                    try:
                        os.remove(txt_path)
                    except Exception:
                        pass
                    print(" done.")
                    return text
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"   CLI whisper error: {e}", file=sys.stderr)
    
    # Method 3: Try using ffmpeg + curl to a free transcription API (if available)
    # For now, fall back to manual input
    print("\n⚠️ Automatic transcription not available.", file=sys.stderr)
    print("   Install OpenAI Whisper: pip install openai-whisper", file=sys.stderr)
    print("   Or install whisper-cli: brew install whisper", file=sys.stderr)
    print(f"   Audio file saved at: {path}", file=sys.stderr)
    
    # Fallback: Prompt for manual input
    try:
        manual_input = input("   Type what you said (or press Enter to skip): ").strip()
        return manual_input
    except (EOFError, KeyboardInterrupt):
        return ""


# =========================================================
#  MAIN PROGRAM
# =========================================================

def print_divider():
    print("\n" + "-" * 60 + "\n")


def print_menu():
    """Print command menu."""
    print("\nCommands:")
    print("  Press Enter        - Start/stop recording")
    print("  'q'                - Quit")
    print("  'clear'            - Clear conversation memory")
    print("  'train'             - Add training example")
    print("  'instruction'       - Add custom instruction")
    print("  'rule'              - Add custom rule")
    print("  'personality'       - Update personality")
    print("  'tasks'             - Show tasks")
    print("  'add-task'          - Add a task")
    print("  'complete-task'     - Complete a task")
    print("  'show-training'     - Show current training data")
    print("  'show-prompt'        - Show system prompt sent to Ollama")
    print()


def main():
    print("🎙️  Ollama Voice Agent (Local LLM)")
    print(f"Model: {OLLAMA_MODEL}")
    print(f"Base URL: {OLLAMA_BASE_URL}\n")
    # Validate password before proceeding. This ensures the agent only runs
    # when the user provides the correct password stored in .env as AGENT_PASSWORD.
    validate_password_or_exit()

    if not check_ollama_connection():
        sys.exit(1)
    
    # Load conversation and training data
    conversation = load_conversation()
    training_data = load_training_data()
    system_prompt = build_system_prompt(training_data)
    
    # Show loaded training data summary
    num_instructions = len(training_data.get("instructions", []))
    num_rules = len(training_data.get("rules", []))
    num_examples = len(training_data.get("examples", []))
    if num_instructions > 0 or num_rules > 0 or num_examples > 0:
        print(f"📖 Training data loaded: {num_instructions} instructions, {num_rules} rules, {num_examples} examples")
    
    if len(conversation) > 0:
        print(f"📚 Loaded {len(conversation)} previous messages\n")
    
    print_menu()
    
    while True:
        try:
            user_input = input("Command or Enter to speak: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            save_conversation(conversation)
            break
        
        if user_input == "q":
            save_conversation(conversation)
            print("👋 Goodbye!")
            break
        
        elif user_input == "clear":
            clear_memory()
            conversation = []
            print("🔄 Memory cleared.\n")
            continue
        
        elif user_input == "train":
            try:
                user_msg = input("User message: ").strip()
                assistant_msg = input("Assistant response: ").strip()
                if user_msg and assistant_msg:
                    add_training_example(user_msg, assistant_msg)
                    training_data = load_training_data()
                    system_prompt = build_system_prompt(training_data)
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Training cancelled.")
            continue
        
        elif user_input == "instruction":
            try:
                instruction = input("New instruction: ").strip()
                if instruction:
                    add_instruction(instruction)
                    training_data = load_training_data()
                    system_prompt = build_system_prompt(training_data)
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Operation cancelled.")
            continue
        
        elif user_input == "rule":
            try:
                rule = input("New rule: ").strip()
                if rule:
                    add_rule(rule)
                    training_data = load_training_data()
                    system_prompt = build_system_prompt(training_data)
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Operation cancelled.")
            continue
        
        elif user_input == "personality":
            try:
                personality = input("New personality (e.g., 'professional, formal, technical'): ").strip()
                if personality:
                    update_personality(personality)
                    training_data = load_training_data()
                    system_prompt = build_system_prompt(training_data)
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Operation cancelled.")
            continue
        
        elif user_input == "tasks":
            tasks_context = get_tasks_context()
            print(f"\n{tasks_context}\n")
            continue
        
        elif user_input == "add-task":
            try:
                task = input("Task description: ").strip()
                if task:
                    add_task(task)
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Operation cancelled.")
            continue
        
        elif user_input == "complete-task":
            try:
                task_id = int(input("Task ID to complete: ").strip())
                complete_task(task_id)
            except ValueError:
                print("⚠️ Invalid task ID.")
            except (EOFError, KeyboardInterrupt):
                print("\n⚠️ Operation cancelled.")
            continue
        
        elif user_input == "show-training":
            print("\nCurrent Training Data:")
            print(json.dumps(training_data, indent=2))
            print()
            continue
        
        elif user_input == "show-prompt":
            print("\n" + "="*60)
            print("Current System Prompt (sent to Ollama):")
            print("="*60)
            print(system_prompt)
            print("="*60 + "\n")
            continue
        
        elif user_input == "":
            # Start recording
            try:
                print("🎤 Recording... Press Enter again to stop.")
                print("   (Make sure your microphone is enabled and working)")
                
                with record_wav(sample_rate=16000, channels=1) as ctrl:
                    try:
                        input()
                    except (EOFError, KeyboardInterrupt):
                        print("\n⚠️ Recording interrupted.")
                        ctrl.stop()
                        continue
                    ctrl.stop()
                
                wav_path = getattr(record_wav, "last_path", None)
                if not wav_path or not os.path.exists(wav_path):
                    print("⚠️ No audio captured. Check microphone permissions.")
                    print("   macOS: System Settings → Privacy & Security → Microphone")
                    continue
                
                file_size = os.path.getsize(wav_path)
                print(f"💾 Audio saved ({file_size} bytes)")
                
                if file_size < 1000:
                    print("⚠️ Very small audio file — check your microphone input.")
                    print(f"   File saved at: {wav_path} (for debugging)")
                    if os.getenv("KEEP_AUDIO_FILES", "").lower() != "true":
                        print("   Set KEEP_AUDIO_FILES=true in .env to keep audio files")
                
                print("🧾 Transcribing audio...")
                text = transcribe(wav_path)
                
                # Clean up (unless keeping for debugging)
                if os.getenv("KEEP_AUDIO_FILES", "").lower() != "true":
                    try:
                        os.remove(wav_path)
                    except Exception:
                        pass
                else:
                    print(f"   Audio file kept: {wav_path}")
                
                if not text or text.lower() == "silence":
                    print("(No transcription or silence detected)")
                    print("   Make sure you spoke clearly and the microphone is working.")
                    continue
                
                print_divider()
                print(f"🗣️ You: {text}")
                conversation.append({"role": "user", "content": text})
                
                # Add tasks context if available
                tasks_context = get_tasks_context()
                if "No active tasks" not in tasks_context:
                    # Include tasks in the user message context
                    conversation[-1]["content"] = f"{text}\n\n{tasks_context}"
                
                print("\n🤔 Thinking...")
                
                # Reload training data and rebuild system prompt to ensure it's current
                # (in case training data was modified externally or needs refresh)
                training_data = load_training_data()
                system_prompt = build_system_prompt(training_data)
                
                # Get training examples to inject as few-shot prompts
                training_examples = training_data.get("examples", [])
                
                # Prepare messages with system prompt and training examples
                messages = conversation.copy()
                
                # Debug: Show what we're sending if DEBUG env var is set
                if os.getenv("DEBUG", "").lower() == "true":
                    print("\n[DEBUG] Training examples being used:")
                    for i, ex in enumerate(training_examples[:5], 1):
                        print(f"  Example {i}:")
                        print(f"    User: {ex.get('user', '')}")
                        print(f"    Assistant: {ex.get('assistant', '')}")
                    print(f"\n[DEBUG] System prompt length: {len(system_prompt)} characters")
                    print(f"[DEBUG] Messages count: {len(messages)}")
                
                response = ollama_chat(messages, system_prompt=system_prompt, training_examples=training_examples)
                
                if response:
                    conversation.append({"role": "assistant", "content": response})
                    print(f"\n🤖 Assistant: {response}")
                    print_divider()
                    
                    print("🗣️ Speaking reply...")
                    say(response)
                    
                    save_conversation(conversation)
                else:
                    print("⚠️ No response from Ollama.")
            except Exception as e:
                print(f"❌ Error during recording/transcription: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                continue


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Exiting.")
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()

