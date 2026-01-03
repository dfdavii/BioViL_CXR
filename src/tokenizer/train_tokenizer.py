from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from pathlib import Path

def train_tokenizer(text_path, save_dir, vocab_size=32000):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Create a WordPiece tokenizer (like BERT)
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),  # Normalize unicode text
    ])
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    # Load the processed report text
    with open(text_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Define and train
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )

    tokenizer.train_from_iterator(lines, trainer)

    # Save tokenizer
    tokenizer.save(str(save_dir / "radiology_tokenizer.json"))

    print(f"✅ Tokenizer trained and saved to {save_dir}/radiology_tokenizer.json")
    print(f"Vocabulary size: {vocab_size}")

if __name__ == "__main__":
    train_tokenizer(
        text_path="data/processed/cxr_for_tokenizer.txt",  # ✅ Use processed file
        save_dir="data/tokenizer/",
        vocab_size=32000
    )

