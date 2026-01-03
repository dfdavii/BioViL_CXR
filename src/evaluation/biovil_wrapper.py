
import torch
import torch.nn.functional as F
from torchvision import transforms
from tokenizers import Tokenizer
import yaml
from src.config.config import CXRConfig
from pathlib import Path

class BioViLEvaluator:
    """
    Wrapper around your BioViL model to add evaluation methods
    needed for zero-shot classification and phrase grounding
    """
    
    def __init__(self, model, tokenizer, device, image_size=512):
        """
        Args:
            model: Your trained BioViL model
            tokenizer: Tokenizer for text encoding
            device: torch.device
            image_size: Image size for transforms
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.image_size = image_size
        self.model.eval()
    
    def get_image_transforms(self):
        """
        Get image transforms (should match training)
        Adjust based on what you used during training
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.CenterCrop(self.image_size),
            transforms.RandomAffine(
                degrees=5, translate=(0.02, 0.02), scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    
    def encode_text(self, text_list):
        """
        Encode a list of text strings to embeddings
        
        Args:
            text_list: List of strings, e.g., ["pneumonia", "normal"]
        
        Returns:
            text_embeddings: [N, embedding_dim] tensor
        """
        # Tokenize all texts
        encodings = [self.tokenizer.encode(text, add_special_tokens=True) for text in text_list]
        
        # Find max length
        max_len = max(len(enc.ids) for enc in encodings)
        
        # Pad and create tensors
        input_ids = []
        attention_masks = []
        
        for enc in encodings:
            ids = enc.ids[:max_len]
            
            # Pad
            padding_length = max_len - len(ids)
            ids = ids + [0] * padding_length
            mask = [1] * len(enc.ids) + [0] * padding_length
            
            input_ids.append(ids)
            attention_masks.append(mask)
        
        input_ids = torch.tensor(input_ids, dtype=torch.long).to(self.device)
        attention_masks = torch.tensor(attention_masks, dtype=torch.long).to(self.device)
        
        # Encode with model
        with torch.no_grad():
            text_embeddings = self.model.get_text_embedding(input_ids, attention_masks)
        
        return text_embeddings  # [N, embedding_dim]
    
    def encode_image(self, images):
        """
        Encode images to global embeddings
        
        Args:
            images: [B, 3, H, W] tensor
        
        Returns:
            image_embeddings: [B, embedding_dim] tensor (global embeddings)
        """
        with torch.no_grad():
            _, global_embeddings = self.model.get_image_embedding(images)
        
        return global_embeddings  # [B, embedding_dim]
    
    def get_patch_embeddings(self, images):
        """
        Get spatial patch embeddings for phrase grounding
        
        Args:
            images: [B, 3, H, W] tensor
        
        Returns:
            patch_embeddings: [B, embedding_dim, H', W'] spatial feature maps
        """
        with torch.no_grad():
            local_embeddings, _ = self.model.get_image_embedding(images)
        
        # local_embeddings is [B, H, W, embedding_dim] from your model
        # Need to permute to [B, embedding_dim, H, W] for standard conv format
        patch_embeddings = local_embeddings.permute(0, 3, 1, 2)  # [B, embedding_dim, H, W]
        
        return patch_embeddings
    
    def compute_zero_shot_logits(self, images, text_prompts):
        """
        Compute similarity logits for zero-shot classification
        
        Args:
            images: [B, 3, H, W] tensor
            text_prompts: List of strings
        
        Returns:
            logits: [B, N_classes] similarity scores
        """
        # Encode text prompts once
        text_embeds = self.encode_text(text_prompts)  # [N, embedding_dim]
        text_embeds = F.normalize(text_embeds, dim=-1)
        
        # Encode images
        img_embeds = self.encode_image(images)  # [B, embedding_dim]
        img_embeds = F.normalize(img_embeds, dim=-1)
        
        # Compute similarity
        logits = torch.matmul(img_embeds, text_embeds.T)  # [B, N]
        
        return logits


def load_biovil_for_evaluation(checkpoint_path, config_path, device, root=None):
    """
    Load your trained BioViL model for evaluation
    
    Args:
        checkpoint_path: Path to biovil_best.pt (can be relative or absolute)
        config_path: Path to your train_biovil.yaml file (can be relative or absolute)
        device: torch.device
        root: Project root path (Path object or str). If None, uses current directory.
    
    Returns:
        evaluator: BioViLEvaluator instance
    """
    # Convert root to Path object
    if root is None:
        root = Path.cwd()
    else:
        root = Path(root)
    
    # Convert checkpoint and config paths to absolute paths
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = root / config_path
    
    print(f"🔹 Loading config from {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Extract configs
    model_cfg = config['model']
    text_cfg = model_cfg['text_encoder']
    image_cfg = model_cfg['image_encoder']
    
    embedding_dim = image_cfg['embedding_dim']
    temperature = model_cfg['temperature']
    image_size = config['general']['image'].get('size', 512)
    
    print(f"   Embedding dim: {embedding_dim}")
    print(f"   Temperature: {temperature}")
    print(f"   Image size: {image_size}")
    
    # Import your model classes
    from src.model.cxr_bert import CXR_BERT
    from src.model.vision_encoder import ResNet50WithProjection
    from src.model.biovil import BioViL
    
    # ---- Load CXR-BERT (text encoder) ----
    # Convert CXR-BERT checkpoint path to absolute
    cxr_bert_path = Path(text_cfg['checkpoint'])
    if not cxr_bert_path.is_absolute():
        cxr_bert_path = root / cxr_bert_path
    
    print(f"🔹 Loading CXR-BERT from {cxr_bert_path}")
    cxr_bert_ckpt = torch.load(str(cxr_bert_path), map_location=device)
    
    # Create text encoder config
    # bert_config = {
    #     'vocab_size': text_cfg['vocab_size'],
    #     'hidden_size': text_cfg['hidden_size'],
    #     'num_hidden_layers': text_cfg['num_hidden_layers'],
    #     'num_attention_heads': text_cfg['num_attention_heads'],
    #     'intermediate_size': text_cfg['intermediate_size'],
    #     'max_position_embeddings': text_cfg['max_position_embeddings'],
    #     'hidden_dropout_prob': text_cfg['hidden_dropout_prob'],
    #     'attention_probs_dropout_prob': text_cfg['attention_probs_dropout_prob'],
    #     'layer_norm_eps': text_cfg['layer_norm_eps'],
    #     'projection_dim': text_cfg['projection_head']['output_dim'],
    # }
    bert_config = CXRConfig(
        vocab_size=text_cfg['vocab_size'],
        hidden_size=text_cfg['hidden_size'],
        num_hidden_layers=text_cfg['num_hidden_layers'],
        num_attention_heads=text_cfg['num_attention_heads'],
        intermediate_size=text_cfg['intermediate_size'],
        max_position_embeddings=text_cfg['max_position_embeddings'],
        hidden_dropout_prob=text_cfg['hidden_dropout_prob'],
        attention_probs_dropout_prob=text_cfg['attention_probs_dropout_prob'],
        layer_norm_eps=float(text_cfg['layer_norm_eps']),
    )
    
    text_encoder = CXR_BERT(bert_config).to(device)
    text_encoder.load_state_dict(cxr_bert_ckpt)
    print(f"✅ CXR-BERT loaded")
    
    # ---- Create Vision Encoder ----
    print(f"🔹 Creating ResNet50 vision encoder")
    image_encoder = ResNet50WithProjection(
        pretrained=False,  # Don't reload pretrained weights
        embedding_dim=embedding_dim,
        projection_hidden_dim=image_cfg['projection_hidden_dim'],
    ).to(device)
    print(f"✅ Vision encoder created")
    
    # ---- Create BioViL Model ----
    print(f"🔹 Creating BioViL model")
    model = BioViL(
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        embedding_dim=embedding_dim,
        temperature=temperature,
    ).to(device)
    
    # ---- Load BioViL checkpoint (state_dict only) ----
    print(f"🔹 Loading BioViL weights from {checkpoint_path}")
    state_dict = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"✅ BioViL weights loaded")
    
    # ---- Load tokenizer ----
    tokenizer_path = Path(model_cfg['tokenizer_path'])
    if not tokenizer_path.is_absolute():
        tokenizer_path = root / tokenizer_path
    
    print(f"🔹 Loading tokenizer from {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"✅ Tokenizer loaded")
    
    # Create evaluator wrapper
    evaluator = BioViLEvaluator(model, tokenizer, device, image_size=image_size)
    
    print(f"\n✅ BioViL evaluation setup complete!")
    return evaluator
