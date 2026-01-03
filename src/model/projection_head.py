
import torch.nn as nn

class ProjectionHead(nn.Module):
    def __init__(self, hidden_size=768, proj_size=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, proj_size),
            nn.ReLU(),
            nn.Linear(proj_size, proj_size)
        )

    def forward(self, x):
        # x: [batch, hidden_size]
        return self.proj(x)
        

class ProjectionHead(nn.Module):
    """
    Two-layer perceptron projection head
    
    Paper: "Each encoder is followed by a modality-specific two-layer perceptron 
    projection model P, which projects the encoded modality to a joint space of 128 dimensions"
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 512,
        proj_size: int = 128,
    ):
        super().__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, proj_size),
        )
        
        self.proj_size = proj_size
    
    def forward(self, x):
        """
        Args:
            x: Input features
        
        Returns:
            Projected embeddings (not normalized - normalize after)
        """
        return self.projection(x)

