import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Any
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
# Import specific class for Qwen2.5-VL
try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None

from PIL import Image
import io
import base64
import logging
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GroundingServer")

app = FastAPI(title="Local Grounding Model Server")

# Global model and processor
model = None
processor = None

class Message(BaseModel):
    role: str
    content: Any

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str

class ChatCompletionResponse(BaseModel):
    id: str = "chatcmpl-local"
    object: str = "chat.completion"
    created: int = 0
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: Optional[Any] = None

def load_model(model_id: str):
    global model, processor
    logger.info(f"Loading model: {model_id}...")
    try:
        # Quantization config for 4-bit loading (crucial for RTX 2060 6GB)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        # Use AutoModelForVision2Seq for automatic model class detection
        # This will correctly load Qwen2-VL-2B-Instruct without architecture mismatch
        from transformers import AutoModelForVision2Seq
        
        # COMPLETE BYPASS OF device_map to avoid accelerate's meta tensor bug
        # The 2B model is small enough (~4GB FP16) to load directly to GPU without device_map
        # Step 1: Load to CPU first (no device_map means no accelerate dispatch)
        # Step 2: Manually move to CUDA
        try:
            logger.info("Loading Qwen2-VL-2B with AutoModelForVision2Seq...")
            model = AutoModelForVision2Seq.from_pretrained(
                model_id, 
                torch_dtype=torch.float16, 
                trust_remote_code=True
                # NO ignore_mismatched_sizes - we want exact match!
                # NO device_map parameter here - this is the key fix!
            )
            
            logger.info("Moving model to CUDA manually...")
            model = model.to("cuda")
            model.eval()
            logger.info("Model successfully loaded to GPU!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise e

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e

@app.get("/health")
async def health():
    """Health check endpoint"""
    if model is None or processor is None:
        return {"status": "loading"}
    return {"status": "ready"}

@app.post("/generate")
async def generate(request: ChatCompletionRequest):
    """Generate endpoint for compatibility"""
    return await chat_completions(request)

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Process input messages to extract text and images
        conversation = []
        
        for msg in request.messages:
            content_items = msg.content
            if isinstance(content_items, str):
                conversation.append({"role": msg.role, "content": [{"type": "text", "text": content_items}]})
                continue
                
            # Handle list of content items (text + image)
            new_content = []
            for item in content_items:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        new_content.append({"type": "text", "text": item.get("text", "")})
                    elif item.get("type") == "image_url":
                        image_url = item.get("image_url", {}).get("url", "")
                        if image_url.startswith("data:image"):
                            # Decode base64 image
                            header, encoded = image_url.split(",", 1)
                            image_data = base64.b64decode(encoded)
                            image = Image.open(io.BytesIO(image_data)).convert("RGB")
                            # Qwen2-VL/UI-TARS expects PIL image object in 'image' field
                            new_content.append({"type": "image", "image": image})

            if new_content:
                conversation.append({"role": msg.role, "content": new_content})

        # Use qwen_vl_utils if available or rely on processor
        try:
            from qwen_vl_utils import process_vision_info
            
            # Qwen2.5-VL requires qwen_vl_utils for processing
            image_inputs, video_inputs = process_vision_info(conversation)
            text = processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
        except ImportError:
             # Fallback if qwen_vl_utils not installed or other model
            logger.warning("qwen_vl_utils not found, attempting manual processing (may fail for Qwen2-VL)")
            raise HTTPException(status_code=500, detail="qwen_vl_utils required for UI-TARS")

        # Generate
        # Fix temperature: must be > 0 or use do_sample=False for greedy decoding
        # For grounding tasks, we only need coordinates so limit tokens to speed up
        max_tokens = min(request.max_tokens, 32) if request.max_tokens else 32
        generation_kwargs = {
            "max_new_tokens": max_tokens,
        }
        
        if request.temperature is not None and request.temperature > 0:
            generation_kwargs["temperature"] = request.temperature
            generation_kwargs["do_sample"] = True
            if request.top_p is not None:
                generation_kwargs["top_p"] = request.top_p
        else:
            # Use greedy decoding (deterministic) when temperature is 0 or None
            generation_kwargs["do_sample"] = False
        
        # Try to generate with error handling for image feature mismatch
        try:
            generated_ids = model.generate(**inputs, **generation_kwargs)
        except Exception as gen_error:
            logger.error(f"Generation error: {gen_error}. Retrying with minimal kwargs...")
            # Retry with absolutely minimal parameters
            generated_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                pixel_values=inputs.pixel_values if hasattr(inputs, 'pixel_values') else None,
                image_grid_thw=inputs.image_grid_thw if hasattr(inputs, 'image_grid_thw') else None,
                max_new_tokens=128,
                do_sample=False
            )
        
        # Decode
        # Trim input tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
        
        # Post-process coordinates to ensure they are within reasonable screen bounds
        # Look for coordinate patterns like (x, y) or "coordinate: (x, y)"
        import re
        coord_match = re.search(r'\((\d+),\s*(\d+)\)', response_text)
        if coord_match:
            x, y = int(coord_match.group(1)), int(coord_match.group(2))
            # Clamp coordinates to reasonable screen bounds (assuming 1920x1080)
            # But give model freedom to express positions
            if x < 5:
                x = max(50, x)  # Avoid extreme edges
            if y < 5:
                y = max(50, y)
            # Update response with clamped coords if we found very edge cases
            if x < 10 or y < 10:
                logger.info(f"Adjusted edge coordinates from {coord_match.group()} to ({x}, {y})")
                response_text = re.sub(r'\(\d+,\s*\d+\)', f'({x}, {y})', response_text, count=1)
        
        return ChatCompletionResponse(
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content=response_text),
                    finish_reason="stop"
                )
            ]
        )

    except Exception as e:
        logger.error(f"Error during generation: {e}")
        # Clean up memory on error
        if 'inputs' in locals(): del inputs
        if 'generated_ids' in locals(): del generated_ids
        torch.cuda.empty_cache()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run local grounding model server")
    # Default to Qwen2-VL-2B-Instruct for stability on lower VRAM GPUs
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-2B-Instruct", help="HuggingFace model ID or local path")
    parser.add_argument("--port", type=int, default=8080, help="Port to run the server on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the server on")
    args = parser.parse_args()
    
    # Ensure HF_HOME is set if passed via env, otherwise default to local 'hf_cache' if not set
    if "HF_HOME" not in os.environ:
        # Default to a local cache dir next to this script if not specified
        local_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")
        os.environ["HF_HOME"] = local_cache
        logger.info(f"Setting HF_HOME to {local_cache}")

    # Pre-load model
    load_model(args.model)
    
    uvicorn.run(app, host=args.host, port=args.port)
