#!/usr/bin/env bash
# AttentionX — Quick Start Script
set -e

echo "⚡ AttentionX — Setup Starting"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Check ffmpeg
if ! command -v ffmpeg &>/dev/null; then
  echo "Installing ffmpeg..."
  sudo apt-get install -y ffmpeg
fi

# Install Python deps
echo "Installing Python dependencies..."
pip install -r requirements.txt -q

# Check API key
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo ""
  echo "⚠  ANTHROPIC_API_KEY not set. Please run:"
  echo "   export ANTHROPIC_API_KEY='sk-ant-...'"
  echo ""
fi

# Create dirs
mkdir -p uploads outputs static

echo ""
echo "✅ Setup complete! Starting server..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🌐 Open: http://localhost:8000"
echo ""

python main.py
