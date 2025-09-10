"""
Model handler for Apple FastVLM-7B
Handles model loading, inference, and image processing
"""

import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
from typing import Optional, Union
import io
import base64

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FastVLMHandler:
    """Handler class for Apple FastVLM-7B model"""
    
    def __init__(self, model_id: str = "apple/FastVLM-7B"):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.IMAGE_TOKEN_INDEX = -200
        self.is_loaded = False
        
    def load_model(self) -> bool:
        """Load the model and tokenizer"""
        try:
            logger.info(f"Loading model {self.model_id} on device: {self.device}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, 
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True,
            )
            
            self.is_loaded = True
            logger.info("Model loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            return False
    
    def preprocess_image(self, image: Union[str, Image.Image, bytes]) -> torch.Tensor:
        """Preprocess image for the model"""
        try:
            # Handle different image input types
            if isinstance(image, str):
                # File path
                img = Image.open(image).convert("RGB")
            elif isinstance(image, bytes):
                # Bytes data
                img = Image.open(io.BytesIO(image)).convert("RGB")
            elif isinstance(image, Image.Image):
                # PIL Image
                img = image.convert("RGB")
            else:
                raise ValueError("Unsupported image type")
            
            # Process image using model's vision processor
            pixel_values = self.model.get_vision_tower().image_processor(
                images=img, 
                return_tensors="pt"
            )["pixel_values"]
            
            return pixel_values.to(self.model.device, dtype=self.model.dtype)
            
        except Exception as e:
            logger.error(f"Failed to preprocess image: {str(e)}")
            raise
    
    def prepare_input_ids(self, prompt: str) -> torch.Tensor:
        """Prepare input IDs with image token placeholder"""
        try:
            # Build chat message
            messages = [{"role": "user", "content": f"<image>\n{prompt}"}]
            
            # Render to string (not tokens) so we can place <image> exactly
            rendered = self.tokenizer.apply_chat_template(
                messages, 
                add_generation_prompt=True, 
                tokenize=False
            )
            
            # Split around image token
            pre, post = rendered.split("<image>", 1)
            
            # Tokenize the text around the image token
            pre_ids = self.tokenizer(
                pre, 
                return_tensors="pt", 
                add_special_tokens=False
            ).input_ids
            
            post_ids = self.tokenizer(
                post, 
                return_tensors="pt", 
                add_special_tokens=False
            ).input_ids
            
            # Splice in the IMAGE token id (-200)
            img_tok = torch.tensor([[self.IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
            input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(self.model.device)
            
            return input_ids
            
        except Exception as e:
            logger.error(f"Failed to prepare input IDs: {str(e)}")
            raise
    
    def generate_response(
        self, 
        image: Union[str, Image.Image, bytes], 
        prompt: str, 
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """Generate response for image and prompt"""
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            # Preprocess image
            pixel_values = self.preprocess_image(image)
            
            # Prepare input IDs
            input_ids = self.prepare_input_ids(prompt)
            attention_mask = torch.ones_like(input_ids, device=self.model.device)
            
            # Generate response
            with torch.no_grad():
                output = self.model.generate(
                    inputs=input_ids,
                    attention_mask=attention_mask,
                    images=pixel_values,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(output[0], skip_special_tokens=True)
            
            # Extract only the generated part (after the prompt)
            # Find the assistant response part
            if "assistant" in response:
                response = response.split("assistant")[-1].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"Failed to generate response: {str(e)}")
            raise
    
    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            "model_id": self.model_id,
            "device": self.device,
            "is_loaded": self.is_loaded,
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__
        }

# Global model handler instance
model_handler = FastVLMHandler()
