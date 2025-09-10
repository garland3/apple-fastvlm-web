#!/bin/bash

# FastVLM-7B Setup with uv
# This script sets up the project using uv for fast package management

echo "🚀 FastVLM-7B Setup with uv"
echo "============================"
echo ""

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    pip install uv
    echo "✅ uv installed!"
else
    echo "✅ uv is already installed"
fi

# Create and activate virtual environment
echo ""
echo "🏗️  Setting up virtual environment..."
uv venv

# Install dependencies
echo ""
echo "📚 Installing dependencies..."
if [ -f "pyproject.toml" ]; then
    echo "Using pyproject.toml..."
    uv pip install -e .
else
    echo "Using requirements.txt..."
    uv pip install -r requirements.txt
fi

echo ""
echo "🔍 Verifying installation..."
uv pip list | grep -E "(torch|transformers|fastapi)"

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Run setup and test: python download_and_test.py"
echo "2. Start the app: ./start.sh"
echo "3. Or run directly: uv run python main.py"
echo ""
echo "📍 App will be available at: http://localhost:8000"
