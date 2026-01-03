"""
Evaluate pretrained CXR-BERT on Masked Language Modeling (MLM) 
and Radiology Section Matching (RSM)
"""

import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from tokenizers import Tokenizer

from src.model.cxr_bert import CXR_BERT
from src.config.config import CXRConfig
from src.data.cxr_dataset import CXRDataset
from src.data.data_collator import DataCollatorForMLMAndRSM
from src.training.losses import rsm_contrastive_loss


def evaluate_mlm_rsm(checkpoint_path, data_path, tokenizer_path, batch_size=16, max_length=512, output_dir="outputs/results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ----------------------------
    # Load tokenizer and dataset
    # ----------------------------
    tokenizer = Tokenizer.from_file(tokenizer_path)
    dataset = CXRDataset(file_path=data_path, tokenizer=tokenizer, max_length=max_length)
    collator = DataCollatorForMLMAndRSM(tokenizer, mlm_probability=0.15, max_length=max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    # ----------------------------
    # Load model and checkpoint
    # ----------------------------
    config = CXRConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=512
    )

    model = CXR_BERT(config).to(device)

    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # ----------------------------
    # Loss functions
    # ----------------------------
    criterion_mlm = torch.nn.CrossEntropyLoss(ignore_index=-100)
    total_loss_mlm = 0
    total_loss_rsm = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating MLM+RSM"):
            input_ids = batch["input_ids"].to(device)
            mlm_labels = batch["mlm_labels"].to(device)
            logits = model(batch["input_ids"].to(device))
            loss = criterion(logits.view(-1, config.vocab_size), mlm_labels.view(-1))

            pos_input_ids = batch["pos_input_ids"].to(device)
            neg_input_ids = batch["neg_input_ids"].to(device)

            # Forward for MLM
            logits = model(input_ids)
            loss_mlm = criterion_mlm(logits.view(-1, config.vocab_size), labels.view(-1))

            # Forward for RSM embeddings
            z_anchor = model.get_cls_embedding(input_ids)
            z_pos = model.get_cls_embedding(pos_input_ids)
            z_neg = model.get_cls_embedding(neg_input_ids)
            loss_rsm = rsm_contrastive_loss(z_anchor, z_pos, z_neg)

            total_loss_mlm += loss_mlm.item()
            total_loss_rsm += loss_rsm.item()
            total_samples += 1

    avg_mlm_loss = total_loss_mlm / total_samples
    avg_rsm_loss = total_loss_rsm / total_samples
    total_loss = avg_mlm_loss + 0.1 * avg_rsm_loss  # weighted like the paper

    perplexity = torch.exp(torch.tensor(avg_mlm_loss)).item()

    # ----------------------------
    # Save results
    # ----------------------------
    os.makedirs(output_dir, exist_ok=True)
    results = {
        "mlm_loss": avg_mlm_loss,
        "rsm_loss": avg_rsm_loss,
        "total_loss": total_loss,
        "perplexity": perplexity,
        "checkpoint": checkpoint_path
    }

    output_path = os.path.join(output_dir, "eval_mlm_rsm.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n===== Evaluation Results (MLM + RSM) =====")
    print(json.dumps(results, indent=4))
    print(f"\n✅ Saved results to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate CXR-BERT on MLM + RSM tasks")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to text corpus for evaluation")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer JSON")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="outputs/results")

    args = parser.parse_args()

    evaluate_mlm_rsm(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        tokenizer_path=args.tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        output_dir=args.output_dir
    )

