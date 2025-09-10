#!/usr/bin/env python3
"""
Download and test script for Apple FastVLM-7B model
This script downloads the model and runs basic tests
"""

import os
import sys
import subprocess
import logging
from pathlib import Path
import requests
from PIL import Image
import io

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def install_requirements():
    """Install required packages using uv"""
    logger.info("Installing required packages using uv...")
    
    # Check if uv is installed
    try:
        subprocess.check_call(["uv", "--version"], 
                            stdout=subprocess.DEVNULL, 
                            stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.info("uv not found, installing uv...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "uv"])
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install uv: {e}")
            logger.info("Falling back to pip...")
            return install_requirements_pip()
    
    try:
        # Install from requirements.txt using uv
        if os.path.exists("requirements.txt"):
            logger.info("Installing from requirements.txt using uv...")
            subprocess.check_call(["uv", "pip", "install", "-r", "requirements.txt"])
        else:
            # Install individual packages
            requirements = [
                "torch",
                "torchvision", 
                "transformers>=4.40.0",
                "Pillow",
                "huggingface_hub",
                "accelerate",
                "fastapi",
                "uvicorn",
                "python-multipart",
                "jinja2"
            ]
            
            logger.info("Installing packages using uv...")
            cmd = ["uv", "pip", "install"] + requirements
            subprocess.check_call(cmd)
        
        logger.info("All packages installed successfully with uv!")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install packages with uv: {e}")
        logger.info("Falling back to pip...")
        return install_requirements_pip()

def install_requirements_pip():
    """Fallback: Install required packages using pip"""
    logger.info("Installing required packages using pip...")
    
    requirements = [
        "torch",
        "torchvision", 
        "transformers>=4.40.0",
        "Pillow",
        "huggingface_hub",
        "accelerate",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "jinja2"
    ]
    
    for package in requirements:
        try:
            logger.info(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install {package}: {e}")
            return False
    
    logger.info("All packages installed successfully with pip!")
    return True

def download_model():
    """Download the model using huggingface-cli"""
    logger.info("Downloading Apple FastVLM-7B model...")
    
    try:
        # Check if huggingface-cli is available
        subprocess.check_call(["huggingface-cli", "--help"], 
                            stdout=subprocess.DEVNULL, 
                            stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.info("Installing huggingface_hub...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub[cli]"])
    
    try:
        # Download the model
        cmd = ["huggingface-cli", "download", "apple/FastVLM-7B"]
        subprocess.check_call(cmd)
        logger.info("Model downloaded successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to download model: {e}")
        return False

def download_test_image():
    """Download a test image"""
    logger.info("Downloading test image...")
    
    test_image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    
    try:
        response = requests.get(test_image_url)
        response.raise_for_status()
        
        with open("test_image.jpg", "wb") as f:
            f.write(response.content)
        
        logger.info("Test image downloaded as 'test_image.jpg'")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download test image: {e}")
        
        # Create a simple test image if download fails
        try:
            from PIL import Image, ImageDraw
            img = Image.new('RGB', (300, 200), color='lightblue')
            draw = ImageDraw.Draw(img)
            draw.text((50, 100), "Test Image", fill='black')
            img.save("test_image.jpg")
            logger.info("Created simple test image")
            return True
        except Exception as e2:
            logger.error(f"Failed to create test image: {e2}")
            return False

def test_model_loading():
    """Test loading the model"""
    logger.info("Testing model loading...")
    
    try:
        from model_handler import FastVLMHandler
        
        # Create handler
        handler = FastVLMHandler()
        
        # Test model info before loading
        info = handler.get_model_info()
        logger.info(f"Model info: {info}")
        
        # Load model
        success = handler.load_model()
        if not success:
            logger.error("Failed to load model")
            return False
        
        logger.info("Model loaded successfully!")
        return handler
        
    except Exception as e:
        logger.error(f"Failed to test model loading: {e}")
        return False

def test_inference(handler):
    """Test model inference"""
    logger.info("Testing model inference...")
    
    if not os.path.exists("test_image.jpg"):
        logger.error("Test image not found")
        return False
    
    try:
        # Test inference
        prompt = "Describe this image in detail."
        response = handler.generate_response("test_image.jpg", prompt, max_new_tokens=128)
        
        logger.info(f"Inference successful!")
        logger.info(f"Prompt: {prompt}")
        logger.info(f"Response: {response}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to test inference: {e}")
        return False

def run_simple_test():
    """Run a simple test without the model handler"""
    logger.info("Running simple transformers test...")
    
    try:
        import torch
        from PIL import Image
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        MID = "apple/FastVLM-7B"
        IMAGE_TOKEN_INDEX = -200
        
        logger.info("Loading tokenizer and model...")
        
        # Load tokenizer
        tok = AutoTokenizer.from_pretrained(MID, trust_remote_code=True)
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            MID,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        
        logger.info("Model loaded, testing inference...")
        
        # Build chat
        messages = [
            {"role": "user", "content": "<image>\nDescribe this image in detail."}
        ]
        rendered = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        pre, post = rendered.split("<image>", 1)
        
        # Tokenize
        pre_ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids
        post_ids = tok(post, return_tensors="pt", add_special_tokens=False).input_ids
        
        # Splice in IMAGE token
        img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
        input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
        attention_mask = torch.ones_like(input_ids, device=model.device)
        
        # Load and preprocess image
        img = Image.open("test_image.jpg").convert("RGB")
        px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
        px = px.to(model.device, dtype=model.dtype)
        
        # Generate
        with torch.no_grad():
            out = model.generate(
                inputs=input_ids,
                attention_mask=attention_mask,
                images=px,
                max_new_tokens=128,
            )
        
        response = tok.decode(out[0], skip_special_tokens=True)
        logger.info(f"Simple test successful!")
        logger.info(f"Response: {response}")
        
        return True
        
    except Exception as e:
        logger.error(f"Simple test failed: {e}")
        return False

def main():
    """Main function"""
    logger.info("=== Apple FastVLM-7B Download and Test Script ===")
    
    # Step 1: Install requirements
    if not install_requirements():
        logger.error("Failed to install requirements")
        return False
    
    # Step 2: Download test image
    if not download_test_image():
        logger.error("Failed to download test image")
        return False
    
    # Step 3: Download model (optional, will download on first use)
    logger.info("Note: Model will be downloaded automatically on first use")
    
    # Step 4: Test model handler
    handler = test_model_loading()
    if handler:
        test_inference(handler)
    else:
        logger.info("Trying simple test...")
        run_simple_test()
    
    logger.info("=== Test completed ===")
    logger.info("You can now run: python main.py to start the FastAPI server")

if __name__ == "__main__":
    main()
