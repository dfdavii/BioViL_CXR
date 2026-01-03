
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from typing import Tuple
from src.model.projection_head import ProjectionHead

class VisionEncoder(nn.Module):
    """
    Vision Encoder: ResNet-50 backbone for chest X-ray feature extraction
    
    Paper specs:
    - Input: [B, 3, 224, 224] chest X-ray images
    - ResNet-50 backbone (pre-trained on ImageNet, fine-tuned on MIMIC-CXR with SimCLR)
    - Output: Grid of local embeddings [B, H/16, W/16, embedding_dim]
    - Can also output global embedding via mean pooling
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        embedding_dim: int = 128,
        use_dilated_conv: bool = True,
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        # Load ResNet-50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove final FC layer and avgpool
        # We want the conv features before pooling for local embeddings
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # ResNet-50 output channels
        self.feature_dim = 2048
        
        # Optional: Add dilated convolutions for higher resolution
        # This helps with segmentation tasks (phrase grounding)
        if use_dilated_conv:
            self._add_dilated_convolutions()
        
        print(f"✅ Vision Encoder: ResNet-50 backbone loaded")
        print(f"   Feature dimension: {self.feature_dim}")
        print(f"   Embedding dimension: {embedding_dim}")
    
    def _add_dilated_convolutions(self):
        """
        Replace some convolutions with dilated versions for higher resolution
        This maintains receptive field while increasing spatial resolution
        """
        # Apply dilations to last residual block (layer4)
        for module in self.backbone[-1]:
            if hasattr(module, 'conv2'):
                module.conv2.dilation = (2, 2)
                module.conv2.padding = (2, 2)
    
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through vision encoder
        
        Args:
            images: [B, 3, 224, 224]
        
        Returns:
            local_features: [B, H/16, W/16, feature_dim]
            global_features: [B, feature_dim]
        """
        # Extract features from backbone
        features = self.backbone(images)  # [B, 2048, 14, 14] (for 224x224 input)
        
        # Reshape for local embeddings
        # [B, feature_dim, H, W] -> [B, H, W, feature_dim]
        B, C, H, W = features.shape
        local_features = features.permute(0, 2, 3, 1)  # [B, H, W, feature_dim]
        
        # Global features via mean pooling
        global_features = F.adaptive_avg_pool2d(features, 1).squeeze(-1).squeeze(-1)  # [B, feature_dim]
        
        return local_features, global_features
        
class ResNet50WithProjection(nn.Module):
    """
    Complete vision encoder with projection head
    
    Paper specs:
    - Local embeddings: V = P_img(E_img(x_img)) ∈ R^(H/16 × W/16 × 128)
    - Global embedding: v = pool(P_img(E_img(x_img))) ∈ R^128
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        embedding_dim: int = 128,
        projection_hidden_dim: int = 512,
    ):
        super().__init__()
        
        # Vision backbone
        self.vision_encoder = VisionEncoder(pretrained=pretrained, embedding_dim=embedding_dim)
        
        # Projection head: 2-layer perceptron
        # Input: ResNet-50 feature dim (2048)
        # Output: embedding_dim (128)
        
        self.projection_head = ProjectionHead(
            input_dim=self.vision_encoder.feature_dim,
            hidden_size=projection_hidden_dim,
            proj_size=embedding_dim
        )
        
        self.embedding_dim = embedding_dim
    
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: Extract and project image features
        
        Args:
            images: [B, 3, 224, 224]
        
        Returns:
            local_embeddings: [B, H/16, W/16, embedding_dim] (normalized)
            global_embedding: [B, embedding_dim] (normalized)
        """
        # Get local and global features from backbone
        local_features, global_features = self.vision_encoder(images)  
        # local_features: [B, H, W, feature_dim]
        # global_features: [B, feature_dim]
        
        B, H, W, C = local_features.shape
        
        # Project local features
        # Reshape: [B, H, W, C] -> [B*H*W, C]
        local_flat = local_features.reshape(B*H*W, C)
        local_projected = self.projection_head(local_flat)  # [B*H*W, embedding_dim]
        
        # Reshape back: [B*H*W, embedding_dim] -> [B, H, W, embedding_dim]
        local_embeddings = local_projected.reshape(B, H, W, self.embedding_dim)
        
        # Project global features
        global_projected = self.projection_head(global_features)  # [B, embedding_dim]
        
        # Mean pool local embeddings to get global from local (optional check)
        global_from_local = local_embeddings.mean(dim=(1, 2))  # [B, embedding_dim]
        
        # L2 normalize (paper requirement)
        local_embeddings = F.normalize(local_embeddings, p=2, dim=-1)
        global_projected = F.normalize(global_projected, p=2, dim=-1)
        
        return {
            "local_embeddings": local_embeddings,      # [B, H, W, 128]
            "global_embedding": global_projected,      # [B, 128]
            "global_from_local": global_from_local,    # [B, 128]
        }
