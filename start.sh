#!/bin/bash

echo "🚀 Starting FastVLM-7B Web Interface..."
echo "=================================="
echo ""

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    pip install uv
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "� Creating virtual environment with uv..."
    uv venv
fi

# Install requirements using uv
echo "📚 Installing requirements with uv..."
uv pip install -r requirements.txt

# Start the server
echo ""
echo "🌟 Starting FastAPI server..."
echo "📍 Open your browser to: http://localhost:8000"
echo "⏹️  Press Ctrl+C to stop the server"
echo ""

# Run with uv
uv run python main.py
