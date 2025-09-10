# Apple FastVLM-7B Web Interface

A modular FastAPI web interface for Apple's FastVLM-7B vision-language model. This application provides a clean separation between model handling, web interface, and inference components.

## Features

- **Modular Design**: Separate model handler, FastAPI app, and inference script
- **Web Interface**: Simple HTML form for uploading images and getting descriptions
- **REST API**: JSON API endpoints for programmatic access
- **Easy Setup**: Automated download and testing scripts
- **Health Monitoring**: Health check and model info endpoints
- **Command Line**: Standalone inference script for batch processing

## Screenshot

![FastVLM-7B Web Interface](image.png)

*The web interface allows you to easily upload images and get AI-powered descriptions using Apple's FastVLM-7B model.*

## Project Structure

```
├── main.py                 # FastAPI web application
├── model_handler.py        # Model loading and inference logic
├── inference.py           # Standalone inference script
├── download_and_test.py    # Setup and testing script
├── requirements.txt       # Python dependencies
├── start.sh              # Startup script
├── templates/
│   └── index.html        # Web interface template
└── README.md
```

## Quick Start

### 1. Install Dependencies and Test Setup

Run the automated setup script:

```bash
python download_and_test.py
```

Or if you prefer using uv directly:

```bash
# Install uv if not already installed
pip install uv

# Install dependencies with uv
uv pip install -r requirements.txt

# Or install the project
uv pip install -e .
```

This will:
- Install all required packages (preferably with uv)
- Download a test image
- Test the model loading and inference
- Download the FastVLM-7B model (on first use)

### 2. Start the Web Application

```bash
# Using the startup script (recommended - uses uv)
./start.sh

# Or with uv run
uv run python main.py

# Or directly with Python
python main.py

# Or with uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 3. Use the Application

- **Web Interface**: Open http://localhost:8000 in your browser
- **API Endpoint**: POST to http://localhost:8000/analyze
- **Health Check**: GET http://localhost:8000/health

## Usage Examples

### Web Interface

1. Open http://localhost:8000
2. Upload an image
3. Enter a prompt (default: "Describe this image in detail.")
4. Click "Analyze Image"
5. View the generated description

### Command Line Inference

```bash
# Basic usage
python inference.py path/to/image.jpg

# With custom prompt
python inference.py path/to/image.jpg --prompt "What objects are in this image?"

# With more tokens
python inference.py path/to/image.jpg --max-tokens 512 --verbose
```

### API Usage

```python
import requests

# Upload image and get analysis
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/analyze',
        files={'file': f},
        data={'prompt': 'Describe this image', 'max_tokens': 256}
    )

result = response.json()
print(result['response'])
```

### Using the Model Handler Directly

```python
from model_handler import FastVLMHandler
from PIL import Image

# Initialize handler
handler = FastVLMHandler()
handler.load_model()

# Run inference
image = Image.open('test.jpg')
response = handler.generate_response(
    image=image,
    prompt="What do you see in this image?",
    max_new_tokens=256
)
print(response)
```

## API Endpoints

### POST /analyze
Upload an image and get AI-generated description.

**Parameters:**
- `file`: Image file (multipart/form-data)
- `prompt`: Text prompt (default: "Describe this image in detail.")
- `max_tokens`: Maximum tokens to generate (default: 128)

**Response:**
```json
{
    "success": true,
    "response": "Generated description...",
    "image": "data:image/jpeg;base64,...",
    "prompt": "Your prompt"
}
```

### GET /health
Check application health and model status.

**Response:**
```json
{
    "status": "healthy",
    "model_id": "apple/FastVLM-7B",
    "device": "cuda",
    "is_loaded": true,
    "cuda_available": true
}
```

### GET /model-info
Get detailed model information.

## System Requirements

- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: 16GB+ recommended (32GB for optimal performance)
- **Storage**: ~15GB for model weights
- **Python**: 3.8+

## Installation Details

### Recommended: Using uv

1. **Install uv** (if not already installed):
```bash
pip install uv
```

2. **Install the project and dependencies**:
```bash
# Option 1: Install from pyproject.toml
uv pip install -e .

# Option 2: Install from requirements.txt
uv pip install -r requirements.txt
```

3. **Download model** (optional, will download on first use):
```bash
huggingface-cli download apple/FastVLM-7B
```

### Alternative: Manual Installation with pip

1. **Install PyTorch with CUDA** (if using GPU):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. **Install other requirements**:
```bash
pip install -r requirements.txt
```

3. **Download model** (optional, will download on first use):
```bash
huggingface-cli download apple/FastVLM-7B
```

## Troubleshooting

### Model Loading Issues

1. **CUDA out of memory**: 
   - Reduce max_tokens or use CPU
   - Close other GPU applications
   - Try `torch.cuda.empty_cache()`

2. **Model download fails**: 
   - Check internet connection
   - Try manual download with `huggingface-cli`
   - Check disk space

3. **Import errors**: 
   - Run `python download_and_test.py` to install dependencies
   - Check Python version (3.8+ required)

### Performance Tips

1. **Use GPU**: Ensure CUDA is properly installed
2. **Optimize memory**: Close other applications when running
3. **Batch processing**: Use the inference script for multiple images

## Model Information

- **Model**: Apple FastVLM-7B
- **Paper**: [FastVLM: Efficient Vision Encoding for Vision Language Models](https://arxiv.org/abs/2412.13303)
- **HuggingFace**: [apple/FastVLM-7B](https://huggingface.co/apple/FastVLM-7B)
- **License**: Apple AMLR License
- **Size**: ~7.76B parameters
- **Capabilities**: Image description, VQA, OCR, chart/diagram analysis

## Development

### Adding New Features

The modular structure makes it easy to extend:

1. **Model changes**: Modify `model_handler.py`
2. **API changes**: Modify `main.py`
3. **New inference modes**: Create new scripts using `model_handler`

### Testing

```bash
# Run full test suite
python download_and_test.py

# Test specific component
python inference.py test_image.jpg --verbose

# Test API
curl -X POST -F "file=@test_image.jpg" -F "prompt=Describe this image" http://localhost:8000/analyze
```

## License

This project is provided for educational and research purposes. The Apple FastVLM-7B model is subject to Apple's AMLR license.
