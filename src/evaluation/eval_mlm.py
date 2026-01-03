

"""
Evaluate pretrained CXR-BERT on Masked Language Modeling (MLM)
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
from src.data.data_collator import DataCollatorForMLM


def evaluate_mlm(checkpoint_path, data_path, tokenizer_path, batch_size=16, max_length=128, output_dir="outputs/results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ----------------------------
    # Load tokenizer and dataset
    # ----------------------------
    tokenizer = Tokenizer.from_file(tokenizer_path)
    dataset = CXRDataset(file_path=data_path, tokenizer=tokenizer, max_length=max_length)
    collator = DataCollatorForMLM(tokenizer, mlm_probability=0.15, max_length=max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    # ----------------------------
    # Load model and checkpoint
    # ----------------------------
    # Load model and checkpoint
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
    # Evaluation loop
    # ----------------------------
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0
    total_correct = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids)  # [B, L, vocab]
            loss = criterion(logits.view(-1, config.vocab_size), labels.view(-1))
            total_loss += loss.item()

            # Compute accuracy (only masked tokens)
            preds = torch.argmax(logits, dim=-1)
            mask = labels != -100
            correct = (preds == labels) & mask
            total_correct += correct.sum().item()
            total_tokens += mask.sum().item()

    avg_loss = total_loss / len(dataloader)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0

    # ----------------------------
    # Save results
    # ----------------------------
    os.makedirs(output_dir, exist_ok=True)
    results = {
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "accuracy": accuracy,
        "checkpoint": checkpoint_path
    }

    output_path = os.path.join(output_dir, "eval_mlm.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n===== Evaluation Results =====")
    print(json.dumps(results, indent=4))
    print(f"\n✅ Saved results to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate CXR-BERT on MLM task")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to text corpus for evaluation")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer JSON")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="outputs/results")

    args = parser.parse_args()

    evaluate_mlm(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        tokenizer_path=args.tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        output_dir=args.output_dir
    )


