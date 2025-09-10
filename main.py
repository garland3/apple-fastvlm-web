"""
FastAPI wrapper for Apple FastVLM-7B model
A simple web interface for vision-language model inference
"""

import os
import io
import base64
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import logging
from model_handler import model_handler

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="FastVLM-7B API", description="API for Apple's FastVLM-7B Vision Language Model")

# Mount static files and templates
templates = Jinja2Templates(directory="templates")

async def load_model():
    """Load the FastVLM model using the model handler"""
    if not model_handler.is_loaded:
        logger.info("Loading FastVLM-7B model...")
        success = model_handler.load_model()
        if not success:
            raise HTTPException(status_code=500, detail="Failed to load model")
        logger.info("Model loaded successfully!")

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    await load_model()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main HTML page"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    prompt: str = Form("Describe this image in detail."),
    max_tokens: int = Form(128)
):
    """Analyze an uploaded image with the given prompt"""
    
    # Check if model is loaded
    if not model_handler.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Generate response using model handler
        response = model_handler.generate_response(
            image=image, 
            prompt=prompt, 
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True
        )
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        return JSONResponse({
            "success": True,
            "response": response,
            "image": f"data:image/jpeg;base64,{img_base64}",
            "prompt": prompt
        })
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    model_info = model_handler.get_model_info()
    return {
        "status": "healthy" if model_handler.is_loaded else "loading",
        **model_info
    }

@app.get("/model-info")
async def model_info():
    """Get detailed model information"""
    return model_handler.get_model_info()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
