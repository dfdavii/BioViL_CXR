"""
Train BioViL with all paths from config file
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Dataset
from torch.optim import AdamW
from tqdm import tqdm
import sys
import os
import json
import yaml
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model.cxr_bert import CXR_BERT
from src.model.vision_encoder import ResNet50WithProjection
from src.model.biovil import BioViL
from src.model.losses import global_alignment_loss
from src.data.dataset_biovil import BioViLDataset
from src.config.config import CXRConfig
from src.data.transforms import get_augmentation
from tokenizers import Tokenizer

# ---- Load Config ----
parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/train_biovil.yaml', help='Path to config file')
args = parser.parse_args()

print(f"Loading config from: {args.config}")
with open(args.config) as f:
    cfg = yaml.safe_load(f)

# ---- Extract Paths from Config ----
paths = cfg['output']
CKPT_DIR = paths['checkpoint_dir']
LOG_DIR = paths['log_dir']
RESULT_DIR = paths['result_dir']
VIZ_DIR = paths.get('visualization_dir', 'outputs/visualizations')

# Create directories
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# ---- Logger ----
log_path = os.path.join(LOG_DIR, "biovil_training.log")
log_file = open(log_path, "w")

def log(msg):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()

# ---- Device ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Using device: {device}")

# ---- Load Config Values ----
model_cfg = cfg['model']
text_cfg = model_cfg['text_encoder']
image_cfg = model_cfg['image_encoder']
loss_cfg = cfg['loss']
training_cfg = cfg['training']
data_cfg = cfg['data']

embedding_dim = image_cfg['embedding_dim']
temperature = loss_cfg['temperature']
lambda_ga = loss_cfg['lambda_ga']
epochs = training_cfg['num_epochs']
batch_size = training_cfg['batch_size']
learning_rate = training_cfg['learning_rate']
max_text_length = data_cfg['max_text_length']

log(f"\n{'='*60}")
log("BioViL Training Configuration")
log(f"{'='*60}")
log(f"Config file: {args.config}")
log(f"Device: {device}")
log(f"Epochs: {epochs}")
log(f"Batch size: {batch_size}")
log(f"Learning rate: {learning_rate}")
log(f"Embedding dim: {embedding_dim}")
log(f"Temperature: {temperature}")
log(f"Lambda GA: {lambda_ga}")
log(f"Max text length: {max_text_length}")
log(f"Checkpoint dir: {CKPT_DIR}")
log(f"Log dir: {LOG_DIR}")
log(f"Result dir: {RESULT_DIR}")

# ---- Load Pretrained CXR-BERT (Phase 1) ----
log("\n📥 Loading pretrained CXR-BERT...")

config = CXRConfig(
    vocab_size=text_cfg['vocab_size'],
    hidden_size=text_cfg['hidden_size'],
    num_hidden_layers=text_cfg['num_hidden_layers'],
    num_attention_heads=text_cfg['num_attention_heads'],
    intermediate_size=text_cfg['intermediate_size'],
    max_position_embeddings=text_cfg['max_position_embeddings'],
    hidden_dropout_prob=text_cfg['hidden_dropout_prob'],
    attention_probs_dropout_prob=text_cfg['attention_probs_dropout_prob'],
    layer_norm_eps=text_cfg['layer_norm_eps'],
)

# Load model
cxr_bert_ckpt_path = torch.load(text_cfg['checkpoint']
text_encoder = CXR_BERT(config).to(device)
text_encoder.load_state_dict(cxr_bert_ckpt_path, map_location=device))
log(f"✅ CXR-BERT loaded from {cxr_bert_ckpt_path}")

# ---- Create Vision Encoder ----
log("\n📥 Creating Vision Encoder...")
image_encoder = ResNet50WithProjection(
    pretrained=image_cfg['pretrained'],
    embedding_dim=image_cfg['embedding_dim'],
    projection_hidden_dim=image_cfg.get('projection_hidden_dim', 512),
).to(device)
log("✅ Vision Encoder created")

# ---- Create BioViL Model ----
log("\n📥 Creating BioViL Model...")
model = BioViL(
    text_encoder=text_encoder,
    image_encoder=image_encoder,
    embedding_dim=embedding_dim,
    temperature=temperature,
).to(device)
log("✅ BioViL model created")

# ---- Load Dataset ----
log("\n📥 Loading Dataset...")
tokenizer_path = data_cfg['tokenizer_path']
tokenizer = Tokenizer.from_file(tokenizer_path)
train_transforms = get_augmentation(split='train', fine_tune=False)


dataset = BioViLDataset(
    reports_csv=data_cfg['report_file'],
    projection_csv=data_cfg['projection_file'],
    tokenizer=tokenizer,
    image_dir=data_cfg['image_dir'],
    split="train",
    max_length=data_cfg['max_text_length']
)

train_size = int((1 - data_cfg.get('val_split', 0.2)) * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

log(f"Dataset split: {train_size} train, {val_size} val")

# ---- DataLoaders ----
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=training_cfg.get('num_workers', 4),
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=training_cfg.get('num_workers', 4),
    pin_memory=True,
)

log(f"DataLoaders: {len(train_loader)} train batches, {len(val_loader)} val batches")

# ---- Optimizer ----
optimizer = AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=training_cfg.get('weight_decay', 0.01),
)

# ---- Training History ----
history = {
    "train_loss": [],
    "val_loss": [],
    "loss_ga": [],
}

best_val_loss = float('inf')
patience_counter = 0
patience = training_cfg.get('early_stopping_patience', 3)

log(f"\n{'='*60}")
log("Starting BioViL Training")
log(f"{'='*60}\n")

# ---- Training Loop ----
for epoch in range(epochs):
    log(f"\n===== Epoch {epoch+1}/{epochs} =====")
    
    # ---- TRAINING ----
    model.train()
    total_train_loss = 0
    total_loss_ga = 0
    
    for batch in tqdm(train_loader, desc="Training"):
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(images, input_ids, attention_mask)
        
        image_emb = output["global_embedding"]
        text_emb = output["text_embedding"]
        
        # Compute loss
        loss_ga = global_alignment_loss(image_emb, text_emb, temperature)
        loss = lambda_ga * loss_ga
        
        loss.backward()
        optimizer.step()
        
        total_train_loss += loss.item()
        total_loss_ga += loss_ga.item()
    
    avg_train_loss = total_train_loss / len(train_loader)
    avg_loss_ga = total_loss_ga / len(train_loader)
    
    log(f"Train Loss: {avg_train_loss:.4f} (GA: {avg_loss_ga:.4f})")
    
    history["train_loss"].append(avg_train_loss)
    history["loss_ga"].append(avg_loss_ga)
    
    # ---- VALIDATION ----
    model.eval()
    total_val_loss = 0
    total_val_loss_ga = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            output = model(images, input_ids, attention_mask)
            
            image_emb = output["global_embedding"]
            text_emb = output["text_embedding"]
            
            loss_ga = global_alignment_loss(image_emb, text_emb, temperature)
            loss = lambda_ga * loss_ga
            
            total_val_loss += loss.item()
            total_val_loss_ga += loss_ga.item()
    
    avg_val_loss = total_val_loss / len(val_loader)
    avg_val_loss_ga = total_val_loss_ga / len(val_loader)
    
    log(f"Val Loss: {avg_val_loss:.4f} (GA: {avg_val_loss_ga:.4f})")
    
    history["val_loss"].append(avg_val_loss)
    
    # ---- Model Selection ----
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        
        best_ckpt_path = os.path.join(CKPT_DIR, "biovil_best.pt")
        torch.save(model.state_dict(), best_ckpt_path)
        log(f"✅ New best! Saved to {best_ckpt_path}")
    else:
        patience_counter += 1
        log(f"⚠️ No improvement ({patience_counter}/{patience})")
    
    # Save epoch checkpoint
    ckpt_path = os.path.join(CKPT_DIR, f"biovil_epoch{epoch+1}.pt")
    torch.save(model.state_dict(), ckpt_path)
    log(f"✅ Saved: {ckpt_path}")
    
    # Early stopping
    if patience_counter >= patience:
        log(f"\n⏹️ Early stopping! No improvement for {patience} epochs")
        break

# ---- Save Training History ----
history_path = os.path.join(RESULT_DIR, "biovil_history.json")
with open(history_path, "w") as f:
    json.dump(history, f, indent=4)
log(f"\n✅ Training history saved to {history_path}")

# ---- Summary ----
log(f"\n{'='*60}")
log("Training Complete!")
log(f"{'='*60}")
log(f"Best model: {os.path.join(CKPT_DIR, 'biovil_best.pt')}")
log(f"Best val loss: {best_val_loss:.4f}")
log(f"Training history: {history_path}")
log(f"Logs: {log_path}")
log(f"\nNext steps:")
log(f"1. Analyze: python scripts/analyze_training.py")
log(f"2. Visualize: python scripts/visualize_embeddings.py")
log(f"3. Evaluate: python scripts/eval_zero_shot.py")

log_file.close()

print("\n✅ BioViL training complete!")