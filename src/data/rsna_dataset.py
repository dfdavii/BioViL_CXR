import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import pydicom

class RSNADataset(Dataset):
    """
    RSNA Pneumonia dataset with direct DICOM loading
    No PNG conversion needed - reads DICOM files directly
    """
    
    def __init__(
        self,
        csv_file: str,
        dicom_dir: str,
        tokenizer,
        transforms=None,
        max_length: int = 512,
    ):
        """
        Args:
            csv_file: Path to CSV with labels (train.csv, val.csv, test.csv)
            dicom_dir: Path to directory with DICOM files
            tokenizer: Tokenizer for text prompts
            transforms: Image transformations
            max_length: Max text length
        """
        self.data = pd.read_csv(csv_file)
        self.dicom_dir = Path(dicom_dir)
        self.tokenizer = tokenizer
        self.transforms = transforms
        self.max_length = max_length
        
        # Define class prompts for zero-shot
        self.class_prompts = {
            0: "no pneumonia",
            1: "pneumonia opacity in the lung",
        }
        
        print(f"✅ Loaded {len(self.data)} samples from {csv_file}")
    
    def load_dicom_image(self, patient_id):
        """
        Load and preprocess DICOM image
        
        Args:
            patient_id: Patient ID (filename without extension)
        
        Returns:
            PIL Image
        """
        dicom_path = self.dicom_dir / f"{patient_id}.dcm"
        
        try:
            # Read DICOM
            dcm = pydicom.dcmread(str(dicom_path))
            img_array = dcm.pixel_array
            
            # Normalize to 0-255
            img_array = img_array.astype(np.float32)
            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
            img_array = (img_array * 255).astype(np.uint8)
            
            # Convert to PIL Image (grayscale)
            img = Image.fromarray(img_array, mode='L')
            
            # Convert to RGB (3 channels for ResNet)
            img = img.convert('RGB')
            
            return img
            
        except Exception as e:
            print(f"Error loading {dicom_path}: {e}")
            # Return black image as fallback
            return Image.new('RGB', (512, 512), (0, 0, 0))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        patient_id = row['patient_id']
        label = row['label']
        
        # Load DICOM image directly (no PNG needed!)
        image = self.load_dicom_image(patient_id)
        
        # Apply transforms
        if self.transforms:
            image = self.transforms(image)
        
        # Get text prompt for this class
        text_prompt = self.class_prompts[label]
        
        # Tokenize prompt
        encoding = self.tokenizer.encode(text_prompt, add_special_tokens=True)
        input_ids = encoding.ids[:self.max_length]
        
        # Pad
        if len(input_ids) < self.max_length:
            input_ids = input_ids + [0] * (self.max_length - len(input_ids))
        
        # Attention mask
        attention_mask = [1 if token != 0 else 0 for token in input_ids]
        
        return {
            "image": image,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "patient_id": patient_id,
        }


class RSNAPhraseGroundingDataset(Dataset):
    """
    RSNA dataset for phrase grounding evaluation
    Includes bounding boxes
    """
    
    def __init__(
        self,
        csv_file: str,
        dicom_dir: str,
        tokenizer,
        transforms=None,
        max_length: int = 512,
    ):
        """
        Args:
            csv_file: Path to phrase_grounding.csv
            dicom_dir: Path to DICOM files
            tokenizer: Text tokenizer
            transforms: Image transforms
        """
        self.data = pd.read_csv(csv_file)
        self.dicom_dir = Path(dicom_dir)
        self.tokenizer = tokenizer
        self.transforms = transforms
        self.max_length = max_length
        
        print(f"✅ Loaded {len(self.data)} phrase grounding samples")
    
    def load_dicom_image(self, patient_id):
        """Load DICOM image (same as RSNADataset)"""
        dicom_path = self.dicom_dir / f"{patient_id}.dcm"
        
        try:
            dcm = pydicom.dcmread(str(dicom_path))
            img_array = dcm.pixel_array
            
            img_array = img_array.astype(np.float32)
            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
            img_array = (img_array * 255).astype(np.uint8)
            
            img = Image.fromarray(img_array, mode='L').convert('RGB')
            return img
            
        except Exception as e:
            print(f"Error loading {dicom_path}: {e}")
            return Image.new('RGB', (512, 512), (0, 0, 0))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        patient_id = row['patient_id']
        phrase = row['phrase']
        
        # Load image
        image = self.load_dicom_image(patient_id)
        
        if self.transforms:
            image = self.transforms(image)
        
        # Tokenize phrase
        encoding = self.tokenizer.encode(phrase, add_special_tokens=True)
        input_ids = encoding.ids[:self.max_length]
        
        if len(input_ids) < self.max_length:
            input_ids = input_ids + [0] * (self.max_length - len(input_ids))
        
        attention_mask = [1 if token != 0 else 0 for token in input_ids]
        
        # Bounding box (normalized coordinates)
        bbox = {
            'x_min': row['bbox_x_min'],
            'y_min': row['bbox_y_min'],
            'x_max': row['bbox_x_max'],
            'y_max': row['bbox_y_max'],
        }
        
        return {
            "image": image,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "bbox": bbox,
            "phrase": phrase,
            "patient_id": patient_id,
        }

