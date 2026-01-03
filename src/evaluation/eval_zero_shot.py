"""
Zero-Shot Classification Evaluation for BioViL
------------------------------------------------
Evaluates the pretrained BioViL model on the RSNA Pneumonia dataset
as described in the BioViL paper.

Key differences from training:
- Text prompts are encoded ONCE (not per-sample)
- Dataset only returns images and labels
- Classification based on cosine similarity to fixed prompts
"""
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import pydicom
import json

from src.model.biovil_model import BioViLModel

# -------------------------
# Configuration
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
CHECKPOINT_PATH = "outputs/checkpoints/biovil_best.pt"
CXR_BERT_PATH = "outputs/checkpoints/cxr_bert_best.pt"  # Path to your CXR-BERT checkpoint
TOKENIZER_PATH = "tokenizers/mimic_cxr_tokenizer.json"  # Path to your tokenizer
CSV_FILE = "data/rsna/test.csv"
DICOM_DIR = "data/rsna/stage_2_test_images"
OUTPUT_PATH = "outputs/evaluation/rsna_zero_shot_results.json"

# Hyperparameters (match your training config)
EMBEDDING_DIM = 128
TEMPERATURE_EVAL = 0.07  # Temperature for evaluation (can differ from training)
PROJECTION_HIDDEN_DIM = 512

# Multiple prompt variations (as per paper methodology)
PROMPTS_PNEUMONIA = [
    "pneumonia",
    "lung opacity",
    "consolidation in the lung",
    "findings consistent with pneumonia",
    "opacity in the lung field"
]

PROMPTS_NORMAL = [
    "normal",
    "no pneumonia",
    "clear lungs",
    "normal chest x-ray",
    "no acute disease"
]

# Temperature for scaling (typical values: 0.01 - 0.1)
TEMPERATURE = TEMPERATURE_EVAL

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


# -------------------------
# Simple Dataset for Evaluation Only
# -------------------------
class RSNAEvalDataset(Dataset):
    """
    Simplified RSNA dataset for zero-shot evaluation
    Only returns images and labels (NO TEXT)
    """
    
    def __init__(self, csv_file, dicom_dir, transforms=None):
        self.data = pd.read_csv(csv_file)
        self.dicom_dir = Path(dicom_dir)
        self.transforms = transforms
        print(f"✅ Loaded {len(self.data)} samples for evaluation")
    
    def load_dicom_image(self, patient_id):
        dicom_path = self.dicom_dir / f"{patient_id}.dcm"
        
        try:
            dcm = pydicom.dcmread(str(dicom_path))
            img_array = dcm.pixel_array
            
            # Normalize to 0-255
            img_array = img_array.astype(np.float32)
            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
            img_array = (img_array * 255).astype(np.uint8)
            
            # Convert to RGB
            img = Image.fromarray(img_array, mode='L').convert('RGB')
            return img
            
        except Exception as e:
            print(f"Error loading {dicom_path}: {e}")
            return Image.new('RGB', (512, 512), (0, 0, 0))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = self.load_dicom_image(row['patient_id'])
        
        if self.transforms:
            image = self.transforms(image)
        
        return image, row['label']


# -------------------------
# Load Model
# -------------------------
print(f"\n🔹 Loading BioViL model from {CHECKPOINT_PATH}")

# Import the wrapper
from src.evaluation.biovil_wrapper import load_biovil_for_evaluation

# Load model using training config
model = load_biovil_for_evaluation(
    checkpoint_path=CHECKPOINT_PATH,
    config_path=TRAIN_CONFIG_PATH,
    device=DEVICE
)

print(f"✅ Model loaded successfully")


# -------------------------
# Encode Text Prompts (ONCE)
# -------------------------
print("🔹 Encoding text prompts...")

with torch.no_grad():
    # Encode all positive prompts
    pos_embeds = model.encode_text(PROMPTS_PNEUMONIA)  # [N_pos, D]
    pos_embeds = F.normalize(pos_embeds, dim=-1)
    pos_embed_avg = pos_embeds.mean(dim=0, keepdim=True)  # [1, D]
    
    # Encode all negative prompts
    neg_embeds = model.encode_text(PROMPTS_NORMAL)  # [N_neg, D]
    neg_embeds = F.normalize(neg_embeds, dim=-1)
    neg_embed_avg = neg_embeds.mean(dim=0, keepdim=True)  # [1, D]
    
    # Combine into [2, D] tensor
    text_embeds = torch.cat([pos_embed_avg, neg_embed_avg], dim=0)
    text_embeds = F.normalize(text_embeds, dim=-1)

print(f"✅ Text embeddings shape: {text_embeds.shape}")


# -------------------------
# Load Dataset
# -------------------------
print("🔹 Loading RSNA evaluation dataset...")

# Get transforms from model wrapper
transforms = model.get_image_transforms()

dataset = RSNAEvalDataset(
    csv_file=CSV_FILE,
    dicom_dir=DICOM_DIR,
    transforms=transforms
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)


# -------------------------
# Evaluate
# -------------------------
all_scores = []
all_labels = []
all_predictions = []

print("🔹 Running zero-shot classification...")

with torch.no_grad():
    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        
        # Encode images
        img_embeds = model.encode_image(images)  # [B, D]
        img_embeds = F.normalize(img_embeds, dim=-1)
        
        # Compute similarity [B, 2]
        logits = torch.matmul(img_embeds, text_embeds.T) / TEMPERATURE
        
        # Get probabilities
        probs = F.softmax(logits, dim=1)
        pneumonia_probs = probs[:, 0]  # Probability of pneumonia
        
        # Get predictions (argmax)
        preds = logits.argmax(dim=1)
        
        # Store results
        all_scores.extend(pneumonia_probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(preds.cpu().numpy())


# -------------------------
# Compute Metrics
# -------------------------
all_scores = np.array(all_scores)
all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

# AUC-ROC (main metric in paper)
auc = roc_auc_score(all_labels, all_scores)

# Accuracy
accuracy = accuracy_score(all_labels, all_predictions)

# Precision, Recall, F1
precision, recall, f1, _ = precision_recall_fscore_support(
    all_labels, 
    all_predictions, 
    average='binary'
)

# Per-class metrics
precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
    all_labels, 
    all_predictions, 
    average=None
)


# -------------------------
# Print Results
# -------------------------
print("\n" + "="*60)
print("ZERO-SHOT CLASSIFICATION RESULTS (RSNA Pneumonia)")
print("="*60)
print(f"AUC-ROC:       {auc:.4f}")
print(f"Accuracy:      {accuracy:.4f}")
print(f"Precision:     {precision:.4f}")
print(f"Recall:        {recall:.4f}")
print(f"F1-Score:      {f1:.4f}")
print("\nPer-Class Metrics:")
print(f"  Normal     - Precision: {precision_per_class[0]:.4f}, Recall: {recall_per_class[0]:.4f}, F1: {f1_per_class[0]:.4f}, Support: {support[0]}")
print(f"  Pneumonia  - Precision: {precision_per_class[1]:.4f}, Recall: {recall_per_class[1]:.4f}, F1: {f1_per_class[1]:.4f}, Support: {support[1]}")
print("="*60)


# -------------------------
# Save Results
# -------------------------
results = {
    "auc_roc": float(auc),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "per_class": {
        "normal": {
            "precision": float(precision_per_class[0]),
            "recall": float(recall_per_class[0]),
            "f1": float(f1_per_class[0]),
            "support": int(support[0])
        },
        "pneumonia": {
            "precision": float(precision_per_class[1]),
            "recall": float(recall_per_class[1]),
            "f1": float(f1_per_class[1]),
            "support": int(support[1])
        }
    },
    "num_samples": len(dataset),
    "checkpoint": CHECKPOINT_PATH,
    "temperature": TEMPERATURE,
    "prompts": {
        "pneumonia": PROMPTS_PNEUMONIA,
        "normal": PROMPTS_NORMAL
    }
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=4)

print(f"\n✅ Results saved to {OUTPUT_PATH}")
