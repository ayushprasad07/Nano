# Python Terminal Voice Agent (macOS)

Talk to an AI from your terminal: press Enter, speak, get a spoken reply.

## Prerequisites
- macOS (uses the built-in `say` command for speech output)
- Python 3.9+
- Google Gemini API key

## Setup
```bash
cd /Users/ayushprasad/Desktop/Mac/ai-voice-agent-python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Create a .env file and add GEMINI_API_KEY=your_key_here
```

## Run
```bash
python main.py
```
- Press Enter to start recording, then press Enter again to stop.
- The agent will transcribe your voice, get a response, and speak it back.
- Type `q` then Enter to quit.

## Notes
- Recording uses your default input device. Ensure your mic is enabled (System Settings → Sound → Input).
- If you prefer a different model, set `GEMINI_MODEL` in `.env` (default: `gemini-2.5-flash`).
