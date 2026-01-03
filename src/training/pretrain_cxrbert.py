"""
Pretrain CXR-BERT with Masked Language Modeling (MLM) + Radiology Section Matching (RSM)
as described in "Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing"

Configuration is loaded from configs/train_cxr_bert.yaml
"""

import os
import sys
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from tqdm import tqdm
from tokenizers import Tokenizer
from datetime import datetime
import json
import math

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, project_root)

from src.model.cxr_bert import CXR_BERT
from src.model.projection_head import ProjectionHead
from src.config.config import CXRConfig
from src.data.cxr_dataset import CXRDataset
from src.data.data_collator import DataCollatorForMLMAndRSM
from src.model.losses import rsm_contrastive_loss

# -------------------------
# Load Configuration
# -------------------------
CONFIG_PATH = os.path.join(project_root, "configs/train_cxr_bert.yaml")

print(f"🔹 Loading config from {CONFIG_PATH}")
with open(CONFIG_PATH, 'r') as f:
    config_yaml = yaml.safe_load(f)

# Extract configuration sections
model_cfg = config_yaml['model']
training_cfg = config_yaml['training']
data_cfg = config_yaml['data']
output_cfg = config_yaml['output']

# -------------------------
# Setup and configuration
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create output directories
CKPT_DIR = output_cfg['checkpoint_dir']
LOG_DIR = output_cfg['log_dir']
RESULT_DIR = output_cfg['result_dir']
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Logger
log_path = os.path.join(LOG_DIR, "pretrain_cxrbert.log")
log_file = open(log_path, "a")

def log(msg):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_msg = f"[{timestamp}] {msg}"
    print(log_msg)
    log_file.write(log_msg + "\n")
    log_file.flush()

log("="*70)
log("CXR-BERT Pretraining Started")
log("="*70)
log(f"Config loaded from: {CONFIG_PATH}")
log(f"Device: {device}")

# -------------------------
# Tokenizer
# -------------------------
tokenizer_path = data_cfg['tokenizer_path']
log(f"\n🔹 Loading tokenizer from {tokenizer_path}")

if not os.path.exists(tokenizer_path):
    raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

tokenizer = Tokenizer.from_file(tokenizer_path)
log(f"✅ Tokenizer loaded. Vocab size: {tokenizer.get_vocab_size()}")

# -------------------------
# Dataset
# -------------------------
dataset_file = data_cfg['train_file']
log(f"\n🔹 Loading dataset from {dataset_file}")

if not os.path.exists(dataset_file):
    raise FileNotFoundError(f"Dataset file not found at {dataset_file}")

dataset = CXRDataset(
    file_path=dataset_file,
    tokenizer=tokenizer,
    max_length=data_cfg['max_text_length']
)
log(f"✅ Dataset loaded. Total samples: {len(dataset)}")

# Train/validation split
val_split = data_cfg.get('val_split', 0.1)
train_size = int((1 - val_split) * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(
    dataset, 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(training_cfg['seed'])
)
log(f"   Train samples: {len(train_dataset)}")
log(f"   Val samples: {len(val_dataset)}")

# Data collator
collator = DataCollatorForMLMAndRSM(
    tokenizer=tokenizer,
    mlm_probability=training_cfg['mlm_probability'],
    rsm_probability=training_cfg.get('rsm_probability', 0.15),
    max_length=data_cfg['max_text_length']
)

train_loader = DataLoader(
    train_dataset,
    batch_size=training_cfg['batch_size'],
    shuffle=True,
    collate_fn=collator,
    num_workers=training_cfg['num_workers'],
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=training_cfg['batch_size'],
    shuffle=False,
    collate_fn=collator,
    num_workers=training_cfg['num_workers'],
    pin_memory=True
)

log(f"✅ DataLoaders created")
log(f"   Batch size: {training_cfg['batch_size']}")
log(f"   Train batches: {len(train_loader)}")
log(f"   Val batches: {len(val_loader)}")

# -------------------------
# Model
# -------------------------
log(f"\n🔹 Creating CXR-BERT model")

cxr_config = CXRConfig(
    vocab_size=tokenizer.get_vocab_size(),
    hidden_size=model_cfg['hidden_size'],
    num_hidden_layers=model_cfg['num_hidden_layers'],
    num_attention_heads=model_cfg['num_attention_heads'],
    intermediate_size=model_cfg['intermediate_size'],
    max_position_embeddings=model_cfg['max_position_embeddings'],
    hidden_dropout_prob=model_cfg.get('hidden_dropout_prob', 0.1),
    attention_probs_dropout_prob=model_cfg.get('attention_probs_dropout_prob', 0.1),
    layer_norm_eps=model_cfg.get('layer_norm_eps', 1e-12),
)

model = CXR_BERT(cxr_config).to(device)

# Add projection head for RSM
model.proj_head = ProjectionHead(
    input_dim=cxr_config.hidden_size,
    hidden_size=model_cfg['projection_head']['hidden_size'],
    proj_size=model_cfg['projection_head']['proj_size']
).to(device)

log(f"✅ CXR-BERT model created")
log(f"   Hidden size: {cxr_config.hidden_size}")
log(f"   Layers: {cxr_config.num_hidden_layers}")
log(f"   Attention heads: {cxr_config.num_attention_heads}")
log(f"   Projection output: {model_cfg['projection_head']['proj_size']}")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"   Total parameters: {total_params:,}")
log(f"   Trainable parameters: {trainable_params:,}")

# -------------------------
# Optimizer
# -------------------------
log(f"\n🔹 Creating optimizer")

optimizer = AdamW(
    model.parameters(),
    lr=training_cfg['learning_rate'],
    weight_decay=training_cfg['weight_decay']
)

log(f"✅ Optimizer created")
log(f"   Learning rate: {training_cfg['learning_rate']}")
log(f"   Weight decay: {training_cfg['weight_decay']}")

# Loss function
criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

# -------------------------
# Helper functions
# -------------------------
def evaluate_mlm(model, loader, device):
    """Evaluate MLM performance"""
    model.eval()
    total_loss = 0.0
    total_steps = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            labels = batch["mlm_labels"].to(device)
            
            logits = model(input_ids)
            loss = criterion(logits.view(-1, cxr_config.vocab_size), labels.view(-1))
            
            total_loss += loss.item()
            total_steps += 1
    
    avg_loss = total_loss / total_steps
    ppl = math.exp(min(avg_loss, 20))  # Cap to avoid overflow
    
    return avg_loss, ppl

# -------------------------
# Training loop
# -------------------------
epochs = training_cfg['num_epochs']
log_every = output_cfg.get('log_every_n_steps', 50)
save_every = output_cfg.get('save_every_n_epochs', 1)

history = {
    "train_loss": [],
    "train_mlm": [],
    "train_rsm": [],
    "val_loss": [],
    "val_perplexity": []
}

log(f"\n{'='*70}")
log(f"Starting Training for {epochs} epochs")
log(f"{'='*70}")

best_val_loss = float('inf')

for epoch in range(epochs):
    log(f"\n{'='*70}")
    log(f"Epoch {epoch + 1}/{epochs}")
    log(f"{'='*70}")
    
    # ---- Training ----
    model.train()
    total_train_loss = 0
    total_train_mlm = 0
    total_train_rsm = 0
    
    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
    
    for step, batch in enumerate(progress_bar):
        optimizer.zero_grad()
        
        # --- MLM loss ---
        input_ids = batch["input_ids"].to(device)
        mlm_labels = batch["mlm_labels"].to(device)
        logits = model(input_ids)
        loss_mlm = criterion(logits.view(-1, cxr_config.vocab_size), mlm_labels.view(-1))
        
        # --- RSM loss ---
        rsm_ids1 = batch["rsm_ids1"].to(device)
        rsm_ids2 = batch["rsm_ids2"].to(device)
        cls1 = model.get_cls_embedding(rsm_ids1)
        cls2 = model.get_cls_embedding(rsm_ids2)
        proj1 = F.normalize(model.proj_head(cls1), dim=1)
        proj2 = F.normalize(model.proj_head(cls2), dim=1)
        loss_rsm = rsm_contrastive_loss(proj1, proj2, temperature=0.07)
        
        # --- Total loss ---
        loss = loss_mlm + loss_rsm
        loss.backward()
        optimizer.step()
        
        total_train_loss += loss.item()
        total_train_mlm += loss_mlm.item()
        total_train_rsm += loss_rsm.item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'mlm': f'{loss_mlm.item():.4f}',
            'rsm': f'{loss_rsm.item():.4f}'
        })
        
        # Log periodically
        if (step + 1) % log_every == 0:
            log(f"   Step {step+1}/{len(train_loader)} - "
                f"Loss: {loss.item():.4f} (MLM={loss_mlm.item():.4f}, RSM={loss_rsm.item():.4f})")
    
    # Epoch averages
    avg_train_loss = total_train_loss / len(train_loader)
    avg_train_mlm = total_train_mlm / len(train_loader)
    avg_train_rsm = total_train_rsm / len(train_loader)
    
    log(f"\n📊 Epoch {epoch+1} Training Results:")
    log(f"   Total Loss: {avg_train_loss:.4f}")
    log(f"   MLM Loss: {avg_train_mlm:.4f}")
    log(f"   RSM Loss: {avg_train_rsm:.4f}")
    
    history["train_loss"].append(avg_train_loss)
    history["train_mlm"].append(avg_train_mlm)
    history["train_rsm"].append(avg_train_rsm)
    
    # ---- Validation ----
    log(f"\n🔹 Running validation...")
    val_loss, val_ppl = evaluate_mlm(model, val_loader, device)
    
    log(f"📊 Epoch {epoch+1} Validation Results:")
    log(f"   Validation Loss: {val_loss:.4f}")
    log(f"   Perplexity: {val_ppl:.2f}")
    
    history["val_loss"].append(val_loss)
    history["val_perplexity"].append(val_ppl)
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_ckpt_path = os.path.join(CKPT_DIR, "cxr_bert_best.pt")
        torch.save(model.state_dict(), best_ckpt_path)
        log(f"✅ New best model saved: {best_ckpt_path}")
    
    # Save epoch checkpoint
    if (epoch + 1) % save_every == 0:
        ckpt_path = os.path.join(CKPT_DIR, f"cxr_bert_epoch{epoch + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        log(f"✅ Epoch checkpoint saved: {ckpt_path}")

# -------------------------
# Save training history
# -------------------------
log(f"\n{'='*70}")
log("Training Complete!")
log(f"{'='*70}")

history_path = os.path.join(RESULT_DIR, "pretrain_cxrbert_history.json")
with open(history_path, "w") as f:
    json.dump(history, f, indent=4)
log(f"✅ Training history saved to {history_path}")

log(f"\n📊 Final Results:")
log(f"   Best validation loss: {best_val_loss:.4f}")
log(f"   Final train loss: {history['train_loss'][-1]:.4f}")
log(f"   Final val perplexity: {history['val_perplexity'][-1]:.2f}")

log(f"\n🎯 Pretraining complete!")
log_file.close()
