"""
Define the CXR-BERT model for radiology language understanding.
"""

import torch
import torch.nn as nn
from src.config.config import CXRConfig

# class CXREmbedding(nn.Module):
#     """Token + Position Embeddings for CXR-BERT"""
#     def __init__(self, config: CXRConfig):
#         super().__init__()
#         self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
#         self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
#         self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
#         self.dropout = nn.Dropout(config.hidden_dropout_prob)

#     def forward(self, input_ids):
#         seq_length = input_ids.size(1)
#         positions = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)
#         embeddings = self.token_embeddings(input_ids) + self.position_embeddings(positions)
#         embeddings = self.LayerNorm(embeddings)
#         embeddings = self.dropout(embeddings)
#         return embeddings

# class TransformerBlock(nn.Module):
#     """Single transformer encoder block"""
#     def __init__(self, config: CXRConfig):
#         super().__init__()
#         self.attention = nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, dropout=config.attention_probs_dropout_prob)
#         self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size)
#         self.activation = nn.GELU()
#         self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)
#         self.LayerNorm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
#         self.LayerNorm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
#         self.dropout = nn.Dropout(config.hidden_dropout_prob)

#     def forward(self, x):
#         # Self-attention
#         attn_output, _ = self.attention(x, x, x)
#         x = self.LayerNorm1(x + self.dropout(attn_output))
#         # Feed-forward
#         ff_output = self.linear2(self.activation(self.linear1(x)))
#         x = self.LayerNorm2(x + self.dropout(ff_output))
#         return x

# class CXR_BERT(nn.Module):
#     """BERT model for radiology text with MLM head"""
#     def __init__(self, config: CXRConfig):
#         super().__init__()
#         self.config = config
#         self.embeddings = CXREmbedding(config)
#         self.encoder = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_hidden_layers)])
        
#         from src.model.projection_head import ProjectionHead
#         self.proj_head = ProjectionHead(
#             input_dim=config.hidden_size,
#             hidden_size=512,
#             proj_size=128
#         )
#         self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size)
        
    
#     def get_cls_embedding(self, input_ids, attention_mask=None):
#         """
#         Returns CLS embedding for RSM contrastive loss.
#         """
#         hidden = self.embeddings(input_ids)
#         # mean pooling
#         if attention_mask is not None:
#             mask = attention_mask.unsqueeze(-1)
#             hidden = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
#         else:
#             hidden = hidden.mean(dim=1)
#         return hidden  # [batch, hidden_size]


#     def forward(self, input_ids):
#         x = self.embeddings(input_ids)
#         for block in self.encoder:
#             x = block(x)
#         logits = self.mlm_head(x)
#         return logits


"""
Define the CXR-BERT model for radiology language understanding.
"""

import torch
import torch.nn as nn
from src.config.config import CXRConfig

class CXREmbedding(nn.Module):
    """Token + Position Embeddings for CXR-BERT"""
    def __init__(self, config: CXRConfig):
        super().__init__()
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        positions = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)
        embeddings = self.token_embeddings(input_ids) + self.position_embeddings(positions)
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class TransformerBlock(nn.Module):
    """Single transformer encoder block"""
    def __init__(self, config: CXRConfig):
        super().__init__()
        self.attention = nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, dropout=config.attention_probs_dropout_prob)
        self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.LayerNorm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x):
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        x = self.LayerNorm1(x + self.dropout(attn_output))
        # Feed-forward
        ff_output = self.linear2(self.activation(self.linear1(x)))
        x = self.LayerNorm2(x + self.dropout(ff_output))
        return x

class CXR_BERT(nn.Module):
    """BERT model for radiology text with MLM head"""
    def __init__(self, config: CXRConfig):
        super().__init__()
        self.config = config
        self.embeddings = CXREmbedding(config)
        self.encoder = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_hidden_layers)])
        
        from src.model.projection_head import ProjectionHead
        self.proj_head = ProjectionHead(
            input_dim=config.hidden_size,
            hidden_size=512,
            proj_size=128
        )
        self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size)
    
    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass returning hidden states (for BioViL)
        
        Args:
            input_ids: [B, seq_len]
            attention_mask: [B, seq_len] (not used in current implementation, kept for compatibility)
        
        Returns:
            hidden_states: [B, seq_len, hidden_size]
        """
        x = self.embeddings(input_ids)
        for block in self.encoder:
            x = block(x)
        return x  # Return hidden states, not logits
    
    def forward_mlm(self, input_ids, attention_mask=None):
        """
        Forward pass for MLM training (returns logits)
        
        Args:
            input_ids: [B, seq_len]
            attention_mask: [B, seq_len]
        
        Returns:
            logits: [B, seq_len, vocab_size]
        """
        x = self.forward(input_ids, attention_mask)
        logits = self.mlm_head(x)
        return logits
    
    def get_cls_embedding(self, input_ids, attention_mask=None):
        """
        Returns CLS embedding for RSM contrastive loss.
        """
        hidden = self.forward(input_ids, attention_mask)
        
        # Mean pooling
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)
            hidden = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        else:
            hidden = hidden.mean(dim=1)
        return hidden  # [batch, hidden_size]
