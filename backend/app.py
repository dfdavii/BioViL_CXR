from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import numpy as np
from PIL import Image
import io
import sys
from pathlib import Path
import pydicom
import base64

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation.biovil_wrapper import load_biovil_for_evaluation
import torch.nn.functional as F

app = FastAPI(title="BioViL API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None
device = None
segmentation_model = None

@app.on_event("startup")
async def load_model():
    """Load BioViL model on startup"""
    global model, device, segmentation_model
    
    print("🔄 Loading BioViL model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    checkpoint_path = "outputs/checkpoints/biovil_best.pt"
    config_path = "configs/eval_config.yaml"
    
    model = load_biovil_for_evaluation(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        device=device,
        root=Path(__file__).parent.parent
    )
    
    print(f"✅ Model loaded on {device}")

    try:
        seg_head_path = "outputs/evaluation/linear_probe/linear_probe_head.pth"
        if Path(seg_head_path).exists():
            import torch.nn as nn
            
            # Create segmentation head
            class LinearSegmentationHead(nn.Module):
                def __init__(self, embedding_dim=128):
                    super().__init__()
                    self.head = nn.Conv2d(embedding_dim, 1, kernel_size=1)
                
                def forward(self, features):
                    return torch.sigmoid(self.head(features))
            
            segmentation_model = LinearSegmentationHead().to(device)
            segmentation_model.load_state_dict(torch.load(seg_head_path, map_location=device))
            segmentation_model.eval()
            print(f"✅ Segmentation head loaded")
        else:
            print(f"⚠️  Segmentation head not found at {seg_head_path}")
    except Exception as e:
        print(f"⚠️  Could not load segmentation head: {e}")

def preprocess_image(image_bytes):
    """Convert uploaded image to tensor"""
    try:
        # Try to load as DICOM first
        try:
            dcm = pydicom.dcmread(io.BytesIO(image_bytes))
            img_array = dcm.pixel_array.astype(np.float32)
            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
            img_array = (img_array * 255).astype(np.uint8)
            image = Image.fromarray(img_array, mode='L').convert('RGB')
        except:
            # If not DICOM, load as regular image
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Apply transforms
        transforms = model.get_image_transforms()
        image_tensor = transforms(image).unsqueeze(0).to(device)
        
        return image_tensor, image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "BioViL API is running",
        "model_loaded": model is not None,
        "device": str(device) if device else "unknown"
    }

# Main endpoint that frontend calls
@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    prompts_pneumonia: str = Form(default="pneumonia,lung opacity,consolidation"),
    prompts_normal: str = Form(default="normal,clear lungs,no acute disease")
):
    """
    Zero-shot classification endpoint
    
    Args:
        file: Uploaded X-ray image
        prompts_pneumonia: Comma-separated pneumonia prompts
        prompts_normal: Comma-separated normal prompts
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image_tensor, original_image = preprocess_image(image_bytes)
        
        # Parse prompts
        pneumonia_list = [p.strip() for p in prompts_pneumonia.split(",")]
        normal_list = [p.strip() for p in prompts_normal.split(",")]
        
        # Encode prompts
        all_prompts = pneumonia_list + normal_list
        text_embeds = model.encode_text(all_prompts)
        text_embeds = F.normalize(text_embeds, dim=-1)
        
        # Encode image
        img_embeds = model.encode_image(image_tensor)
        img_embeds = F.normalize(img_embeds, dim=-1)
        
        # Compute similarities
        similarities = torch.matmul(img_embeds, text_embeds.T).squeeze()
        
        # Average scores for each class
        pneumonia_score = similarities[:len(pneumonia_list)].mean().item()
        normal_score = similarities[len(pneumonia_list):].mean().item()
        
        # Softmax for probabilities
        scores_tensor = torch.tensor([pneumonia_score, normal_score])
        probabilities = F.softmax(scores_tensor, dim=0)
        
        prediction = "Pneumonia" if probabilities[0] > probabilities[1] else "Normal"
        confidence = probabilities[0].item() if prediction == "Pneumonia" else probabilities[1].item()
        
        return {
            "prediction": prediction,
            "confidence": float(confidence),
            "scores": {
                "Pneumonia": float(probabilities[0]),
                "Normal": float(probabilities[1])
            },
            "details": f"Predicted {prediction} with {confidence*100:.1f}% confidence"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/phrase-grounding")
async def phrase_grounding(
    file: UploadFile = File(...),
    phrase: str = Form(...)
):
    """
    Phrase grounding endpoint
    
    Args:
        file: Uploaded X-ray image
        phrase: Text phrase to ground
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image_tensor, original_image = preprocess_image(image_bytes)
        
        # Get spatial features
        with torch.no_grad():
            spatial_features = model.get_patch_embeddings(image_tensor)  # [1, 128, H, W]
            
        # Encode phrase
        phrase_emb = model.encode_text([phrase])  # [1, 128]
        phrase_emb = F.normalize(phrase_emb, dim=-1)
        
        # Compute attention map
        spatial_features_norm = F.normalize(spatial_features, dim=1)
        attention = torch.matmul(
            spatial_features_norm.permute(0, 2, 3, 1),  # [1, H, W, 128]
            phrase_emb.T  # [128, 1]
        ).squeeze(-1).squeeze(0)  # [H, W]
        
        # Get max attention location
        attention_np = attention.cpu().numpy()
        max_idx = np.unravel_index(attention_np.argmax(), attention_np.shape)
        
        # Convert attention map to base64 for visualization
        attention_normalized = (attention_np - attention_np.min()) / (attention_np.max() - attention_np.min() + 1e-8)
        attention_rgb = (attention_normalized * 255).astype(np.uint8)
        
        # Simple colormap (hot colormap approximation)
        heatmap = np.zeros((*attention_rgb.shape, 3), dtype=np.uint8)
        heatmap[..., 0] = attention_rgb  # Red channel
        heatmap[..., 1] = (255 - attention_rgb) // 2  # Green channel
        
        heatmap_img = Image.fromarray(heatmap).resize(original_image.size)
        buffered = io.BytesIO()
        heatmap_img.save(buffered, format="PNG")
        heatmap_b64 = base64.b64encode(buffered.getvalue()).decode()
        
        return {
            "phrase": phrase,
            "attention_map": f"data:image/png;base64,{heatmap_b64}",
            "max_location": {"y": int(max_idx[0]), "x": int(max_idx[1])},
            "confidence": float(attention_np.max()),
            "details": f"Located '{phrase}' with attention score {attention_np.max():.3f}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Update the segmentation endpoint
@app.post("/api/segmentation")
async def segmentation(file: UploadFile = File(...)):
    """Segmentation endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if segmentation_model is None:
        return {
            "message": "Segmentation model not loaded. Train the linear probe first.",
            "iou": None,
            "dice": None,
            "area": None,
            "details": "To use segmentation, train the linear probe head first using the few_shot_segmentation notebook."
        }
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image_tensor, original_image = preprocess_image(image_bytes)
        
        # Get patch embeddings
        with torch.no_grad():
            patch_embeddings = model.get_patch_embeddings(image_tensor)  # [1, 128, H, W]
            
            # Apply segmentation head
            mask = segmentation_model(patch_embeddings)  # [1, 1, H, W]
            
            # Upsample to original size
            mask = torch.nn.functional.interpolate(
                mask, 
                size=(512, 512), 
                mode='bilinear', 
                align_corners=False
            )
            
            mask_np = mask.squeeze().cpu().numpy()
        
        # Convert mask to base64 for visualization
        mask_rgb = (mask_np * 255).astype(np.uint8)
        mask_colored = np.zeros((512, 512, 3), dtype=np.uint8)
        mask_colored[..., 2] = mask_rgb  # Blue channel for mask
        mask_colored[..., 1] = mask_rgb // 2  # Some green
        
        # Overlay on original image
        original_resized = original_image.resize((512, 512))
        original_np = np.array(original_resized)
        
        # Blend
        alpha = 0.4
        overlay = (original_np * (1 - alpha) + mask_colored * alpha).astype(np.uint8)
        
        overlay_img = Image.fromarray(overlay)
        buffered = io.BytesIO()
        overlay_img.save(buffered, format="PNG")
        overlay_b64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Calculate metrics (rough estimates)
        mask_area = (mask_np > 0.5).sum()
        
        return {
            "segmentation_mask": f"data:image/png;base64,{overlay_b64}",
            "iou": None,  # Would need ground truth
            "dice": None,  # Would need ground truth
            "area": int(mask_area),
            "details": f"Segmented {mask_area} pixels with confidence threshold 0.5"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
