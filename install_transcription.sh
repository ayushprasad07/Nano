#!/bin/bash
# Quick install script for audio transcription

echo "🎙️ Installing audio transcription support..."

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3 first."
    exit 1
fi

# Install OpenAI Whisper (recommended)
echo "📦 Installing OpenAI Whisper (this may take a few minutes)..."
pip3 install --upgrade openai-whisper

# Install ffmpeg (required for Whisper)
echo "📦 Installing ffmpeg..."
if command -v brew &> /dev/null; then
    brew install ffmpeg
else
    echo "⚠️  Homebrew not found. Please install ffmpeg manually:"
    echo "   macOS: brew install ffmpeg"
    echo "   Ubuntu: sudo apt install ffmpeg"
    echo "   Or download from: https://ffmpeg.org/download.html"
fi

echo ""
echo "✅ Installation complete!"
echo ""
echo "The voice agent will now use OpenAI Whisper for transcription."
echo "Run: python main_ollama.py"

