"""
Define the BioViL model (image-text contrastive pretraining).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

class BioViL(nn.Module):
    """
    BioViL: Biomedical Vision-Language Model
    
    Paper architecture:
    - Image encoder: ResNet-50 → local/global embeddings
    - Text encoder: CXR-BERT → [CLS] token embedding
    - Joint training with contrastive loss
    - Local embeddings for phrase grounding, global for classification
    """
    
    def __init__(
        self,
        text_encoder,  # CXR-BERT from Phase 1
        image_encoder,  # ResNet50WithProjection
        embedding_dim: int = 128,
        temperature: float = 0.5,  # τ2 in paper (for global alignment loss)
    ):
        super().__init__()
        
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        
        print(f"✅ BioViL model initialized")
        print(f"   Embedding dimension: {embedding_dim}")
        print(f"   Temperature (τ2): {temperature}")
    
    def forward(
        self,
        images: torch.Tensor,
        text_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through BioViL
        
        Args:
            images: [B, 3, 224, 224]
            text_ids: [B, seq_len]
            attention_mask: [B, seq_len]
        
        Returns:
            Dictionary with image/text embeddings and logits
        """
        
        # ---- Image encoding ----
        image_out = self.image_encoder(images)
        local_embeddings = image_out["local_embeddings"]      # [B, H, W, 128]
        global_embedding = image_out["global_embedding"]      # [B, 128]
        
        # ---- Text encoding (CXR-BERT) ----
        text_out = self.text_encoder(text_ids, attention_mask)
        
        # Get [CLS] token embedding (from Impression section)
        # Paper: "The text branch uses the Impression section's projected [CLS] token t_I"
        cls_embedding = text_out[:, 0, :]  # [B, hidden_size]
        
        # Project text to embedding space
        text_embedding = self.text_encoder.proj_head(cls_embedding)  # [B, 128]
        text_embedding = F.normalize(text_embedding, p=2, dim=-1)
        
        
        # ---- Compute similarity ----
        # Global alignment: image global embedding vs text embedding
        similarity_logits = global_embedding @ text_embedding.T / self.temperature  # [B, B]
        
        return {
            "local_embeddings": local_embeddings,      # [B, H, W, 128] for phrase grounding
            "global_embedding": global_embedding,      # [B, 128] for classification
            "text_embedding": text_embedding,          # [B, 128]
            "similarity_logits": similarity_logits,    # [B, B] for contrastive loss
        }
    
    def get_image_embedding(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get image embeddings (local and global)"""
        image_out = self.image_encoder(images)
        return image_out["local_embeddings"], image_out["global_embedding"]
    
    def get_text_embedding(
        self,
        text_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get text embedding"""
        text_out = self.text_encoder(text_ids, attention_mask)
        cls_embedding = text_out[:, 0, :]
        
        text_embedding = self.text_encoder.proj_head(cls_embedding)
        text_embedding = F.normalize(text_embedding, p=2, dim=-1)
        return text_embedding
        
    
    def compute_similarity(
        self,
        images: torch.Tensor,
        text_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute image-text similarity scores"""
        _, global_img_emb = self.get_image_embedding(images)
        text_emb = self.get_text_embedding(text_ids, attention_mask)
        
        # Cosine similarity
        similarity = global_img_emb @ text_emb.T  # [B, B]
        return similarity
