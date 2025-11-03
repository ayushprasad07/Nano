# Ollama Voice Agent Setup Guide

This guide will help you set up the Ollama-based voice agent that allows you to train and customize your own local AI assistant.

## Features

- 🎯 **Customizable Training**: Train your assistant on what to say, how to say it, and when to say it
- 🧠 **Local LLM**: Uses Ollama for privacy and offline capability
- 📝 **Task Management**: Remember and track tasks
- 💾 **Persistent Memory**: Conversations saved to memory.json
- 🎓 **Training Examples**: Add examples to guide assistant behavior

## Prerequisites

1. **Install Ollama**: 
   ```bash
   # macOS
   brew install ollama
   
   # Or download from https://ollama.ai
   ```

2. **Start Ollama Server**:
   ```bash
   ollama serve
   ```

3. **Download a Model** (in a new terminal):
   ```bash
   # Recommended models:
   ollama pull llama3.2        # Fast and efficient
   ollama pull llama3          # More capable
   ollama pull mistral         # Alternative option
   ollama pull phi3            # Smaller model
   ```

4. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Install Audio Transcription** (Required for voice commands):
   ```bash
   # Option 1: Use the install script
   ./install_transcription.sh
   
   # Option 2: Manual installation
   pip install openai-whisper
   brew install ffmpeg  # Required for Whisper
   ```
   
   Note: The first time you run Whisper, it will download the model (this may take a few minutes).

## Configuration

Create a `.env` file or set environment variables:

```bash
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434  # Default Ollama URL
OLLAMA_MODEL=llama3.2                   # Model to use

# Optional
KEEP_AUDIO_FILES=false                   # Keep audio files for debugging
```

## Usage

### Run the Ollama Voice Agent

```bash
python main_ollama.py
```

### Commands

- **Press Enter** - Start/stop recording
- `q` - Quit
- `clear` - Clear conversation memory
- `train` - Add a training example (user message + expected response)
- `instruction` - Add a custom instruction for the assistant
- `rule` - Add a rule the assistant should follow
- `personality` - Update the assistant's personality traits
- `tasks` - Show all active tasks
- `add-task` - Add a new task to remember
- `complete-task` - Mark a task as completed
- `show-training` - Display current training data

## Training Your Assistant

### 1. Add Training Examples

When you want the assistant to respond in a specific way:

```
Command: train
User message: Hello
Assistant response: Hey there! How can I help you today?
```

### 2. Add Instructions

Guidelines for how the assistant should behave:

```
Command: instruction
New instruction: Always greet users warmly and ask about their day
```

### 3. Add Rules

Hard constraints the assistant must follow:

```
Command: rule
New rule: Never give medical advice
```

### 4. Set Personality

Define the assistant's character:

```
Command: personality
New personality: professional, technical, detailed
```

## Task Management

The assistant can remember tasks across conversations:

```
Command: add-task
Task description: Remind me to call mom tomorrow

Command: tasks
# Shows all active tasks

Command: complete-task
Task ID to complete: 1
```

Tasks are automatically included in the conversation context.

## File Structure

- `memory.json` - Conversation history
- `training_data.json` - Your custom training data (examples, rules, instructions)
- `tasks.json` - Remembered tasks
- `main_ollama.py` - Ollama-based voice agent

## Transcription

The voice agent uses **OpenAI Whisper** for automatic transcription. The code tries multiple methods in order:

1. **OpenAI Whisper (Python)** - Automatic, recommended ✅
2. **Whisper CLI** - If installed via brew
3. **Manual Input** - Fallback if transcription is unavailable

### Quick Setup:
```bash
./install_transcription.sh
```

Or manually:
```bash
pip install openai-whisper
brew install ffmpeg
```

The first transcription may take longer as it downloads the model.

## Example Training Workflow

1. Start the agent: `python main_ollama.py`
2. Test it: Record a message and see how it responds
3. If response isn't what you want, use `train` to add an example
4. Add `instruction` or `rule` to guide behavior
5. Test again - the assistant should improve!

## Tips

- Start with a few key examples and rules
- Add personality traits that match your needs
- Use tasks for important reminders
- Review training data with `show-training` command
- The assistant learns from your conversation history automatically

## Troubleshooting

**Ollama connection error:**
- Make sure `ollama serve` is running
- Check `OLLAMA_BASE_URL` in your `.env` file

**Model not found:**
- Run `ollama pull <model-name>` to download it
- Check `OLLAMA_MODEL` matches the model name

**No transcription:**
- Install whisper or modify `transcribe()` function
- Use manual input for now

## Privacy

Since this uses local Ollama models, all data stays on your machine:
- No data sent to external APIs
- Conversations stored locally
- Training data kept private

