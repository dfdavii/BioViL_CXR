"""
PyTorch dataset for paired chest X-ray images and text captions.
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import json
import os
import pandas as pd
from src.data.transforms import get_augmentation

class BioViLDataset(Dataset):
    """
    Dataset for BioViL-style training on the Indiana Chest X-ray dataset.
    Uses only Frontal projections and studies that contain an Impression.
    """

    def __init__(
        self,
        reports_csv: str,
        projection_csv: str,
        tokenizer,
        image_dir: str,
        split: str = "train",
        max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_dir = Path(image_dir)
        self.transforms = get_augmentation(split=split)

        # --- Load CSVs ---
        reports_df = pd.read_csv(reports_csv)
        projections_df = pd.read_csv(projection_csv)

        # Filter: only Frontal projections
        projections_df = projections_df[projections_df["projection"].str.lower() == "frontal"]

        # Merge on UID
        merged_df = pd.merge(projections_df, reports_df, on="uid", how="inner")

        # Filter out missing or empty impression text
        merged_df = merged_df.dropna(subset=["impression"])
        merged_df = merged_df[merged_df["impression"].str.strip() != ""]

        # Keep only valid rows
        self.data_df = merged_df.reset_index(drop=True)
        print(f"✅ Loaded {len(self.data_df)} frontal CXR + impression pairs")

    def __len__(self):
        return len(self.data_df)

    def truncate_text(self, text):
        """Trim excessively long text before tokenization."""
        if not isinstance(text, str) or not text.strip():
            return ""
        char_limit = self.max_length * 4
        if len(text) <= char_limit:
            return text
        cutoff = text.rfind('.', 0, char_limit)
        return text[:cutoff + 1].strip() if cutoff != -1 else text[:char_limit].strip()

    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        uid = row["uid"]

        # ---- Load image ----
        filename = row["filename"]
        img_path = self.image_dir / filename
        image = Image.open(img_path).convert("RGB")
        image = self.transforms(image)

        # ---- Load and tokenize text ----
        text = self.truncate_text(str(row["impression"]))

        text_enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "image": image,  # tensor [3, H, W]
            "input_ids": text_enc["input_ids"].squeeze(0),
            "attention_mask": text_enc["attention_mask"].squeeze(0),
        }
        
        
        