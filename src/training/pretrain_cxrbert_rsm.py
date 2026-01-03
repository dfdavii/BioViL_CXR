import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from tqdm import tqdm
from src.model.cxr_bert import CXR_BERT
from src.config.config import CXRConfig
from src.data.cxr_section_dataset import CXRSplitDataset
from src.data.data_collator_rsm import DataCollatorForRSM
from tokenizers import Tokenizer

# Paths
CHECKPOINT_PATH = "outputs/checkpoints/cxr_bert_epoch3.pt"
TOKENIZER_PATH = "data/tokenizer/radiology_tokenizer.json"
COMBINED_TEXT = "data/processed/combined_findings_impression.txt"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tokenizer
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

# Dataset
dataset = CXRSplitDataset(COMBINED_TEXT, tokenizer, max_length=512)
train_size = int(0.9*len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])
collator = DataCollatorForRSM(tokenizer)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collator)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collator)

# Model
config = CXRConfig(
    vocab_size=tokenizer.get_vocab_size(),
    hidden_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    intermediate_size=512,
    max_position_embeddings=512
)
model = CXR_BERT(config).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))

optimizer = AdamW(model.parameters(), lr=5e-5)
criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

# Training loop (MLM + RSM placeholder)
epochs = 3
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader):
        f_ids = batch["input_findings"].to(device)
        i_ids = batch["input_impression"].to(device)
        labels_f = batch["labels_findings"].to(device)
        labels_i = batch["labels_impression"].to(device)

        optimizer.zero_grad()
        logits_f = model(f_ids)
        logits_i = model(i_ids)
        mlm_loss = criterion(logits_f.view(-1, config.vocab_size), labels_f.view(-1))
        mlm_loss += criterion(logits_i.view(-1, config.vocab_size), labels_i.view(-1))

        # TODO: add RSM contrastive loss here
        loss = mlm_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Train loss: {total_loss/len(train_loader):.4f}")

