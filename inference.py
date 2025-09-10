#!/usr/bin/env python3
"""
Simple inference script for Apple FastVLM-7B
Can be used independently or imported by other modules
"""

import argparse
import sys
import os
from pathlib import Path
from model_handler import FastVLMHandler
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_inference(image_path: str, prompt: str, max_tokens: int = 256):
    """Run inference on a single image"""
    
    # Check if image exists
    if not os.path.exists(image_path):
        logger.error(f"Image file not found: {image_path}")
        return None
    
    # Initialize model handler
    handler = FastVLMHandler()
    
    # Load model
    logger.info("Loading model...")
    success = handler.load_model()
    if not success:
        logger.error("Failed to load model")
        return None
    
    # Run inference
    try:
        logger.info(f"Running inference on: {image_path}")
        logger.info(f"Prompt: {prompt}")
        
        response = handler.generate_response(
            image=image_path,
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True
        )
        
        logger.info("Inference completed successfully!")
        return response
        
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return None

def main():
    """Main function for command line usage"""
    parser = argparse.ArgumentParser(description='Run FastVLM-7B inference')
    parser.add_argument('image', help='Path to image file')
    parser.add_argument('--prompt', '-p', default='Describe this image in detail.', 
                       help='Prompt for the model')
    parser.add_argument('--max-tokens', '-m', type=int, default=256,
                       help='Maximum number of tokens to generate')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Run inference
    response = run_inference(args.image, args.prompt, args.max_tokens)
    
    if response:
        print("\n" + "="*50)
        print("INFERENCE RESULT")
        print("="*50)
        print(f"Image: {args.image}")
        print(f"Prompt: {args.prompt}")
        print("-"*50)
        print("Response:")
        print(response)
        print("="*50)
    else:
        print("Inference failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
