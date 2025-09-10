# UV Integration Summary

This project now supports and recommends using `uv` for fast Python package management.

## What Changed

### 1. New Files Added
- `pyproject.toml` - Modern Python project configuration with uv support
- `setup_uv.sh` - Dedicated setup script using uv
- Updated `start.sh` to use uv by default

### 2. Updated Scripts
- `download_and_test.py` now tries uv first, falls back to pip
- `start.sh` uses uv for installation and running
- `README.md` includes uv installation instructions

### 3. Benefits of Using uv
- **Faster installations** - uv is significantly faster than pip
- **Better dependency resolution** - More reliable dependency management
- **Virtual environment management** - Integrated venv creation
- **Lock file support** - Better reproducible builds

## Quick Start with uv

```bash
# 1. Setup everything with uv
./setup_uv.sh

# 2. Test the setup
python test_structure.py

# 3. Download model and test
python download_and_test.py

# 4. Start the app
./start.sh
```

## Alternative Commands

```bash
# Install uv
pip install uv

# Create virtual environment
uv venv

# Install dependencies
uv pip install -r requirements.txt
# OR
uv pip install -e .

# Run the application
uv run python main.py

# Run inference
uv run python inference.py test_image.jpg
```

## Fallback to pip

All scripts maintain backward compatibility with pip if uv is not available or preferred.

The setup script will automatically fall back to pip if uv installation fails.
