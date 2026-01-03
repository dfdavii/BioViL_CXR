
import torch
import torch.nn.functional as F

def rsm_contrastive_loss(findings_emb, impression_emb, temperature=0.1):
    """
    InfoNCE-style loss between Findings and Impression embeddings.
    
    findings_emb: [batch, proj_dim]
    impression_emb: [batch, proj_dim]
    """
    # Normalize embeddings
    f = F.normalize(findings_emb, dim=1)
    i = F.normalize(impression_emb, dim=1)

    # Cosine similarity
    sim_matrix = f @ i.T  # [batch, batch]

    # Temperature scaling
    sim_matrix = sim_matrix / temperature

    # Targets: diagonal elements are positives
    targets = torch.arange(sim_matrix.size(0), device=sim_matrix.device)

    # Cross-entropy loss
    loss_f2i = F.cross_entropy(sim_matrix, targets)  # f->i
    loss_i2f = F.cross_entropy(sim_matrix.T, targets)  # i->f

    return (loss_f2i + loss_i2f) / 2
 
def global_alignment_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: float = 0.5,
    ) -> torch.Tensor:
    """
    Global Alignment Loss (Equation 2 from paper)
    
    Symmetric contrastive loss for aligning image and text embeddings
    
    Args:
        image_embeddings: [B, embedding_dim] - L2 normalized
        text_embeddings: [B, embedding_dim] - L2 normalized
        temperature: τ2 (paper uses 0.5)
    
    Returns:
        loss: scalar
    
    Paper equation:
    L_GA = -1/N * Σ[log(exp(v_i·t_i/τ2) / Σ_j exp(v_i·t_j/τ2)) 
                   + log(exp(t_i·v_i/τ2) / Σ_j exp(t_i·v_j/τ2))]
    """
    
    # Compute similarity matrix
    # [B, B]: similarity[i, j] = image_i · text_j
    logits = image_embeddings @ text_embeddings.T / temperature
    
    # Create labels (diagonal: i matches i)
    batch_size = image_embeddings.size(0)
    labels = torch.arange(batch_size, device=image_embeddings.device)
    
    # Image-to-text loss
    loss_i2t = F.cross_entropy(logits, labels)
    
    # Text-to-image loss
    loss_t2i = F.cross_entropy(logits.T, labels)
    
    # Symmetric loss (average both directions)
    loss = (loss_i2t + loss_t2i) / 2
    
    return loss


def biovil_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    mlm_logits: torch.Tensor,
    mlm_labels: torch.Tensor,
    temperature: float = 0.5,
    lambda_ga: float = 0.5,
) -> torch.Tensor:
    """
    Combined BioViL loss
    
    Paper: L_joint = λ_GA * L_GA + L_MLM
    
    Args:
        image_embeddings: [B, 128]
        text_embeddings: [B, 128]
        mlm_logits: [B*seq_len, vocab_size]
        mlm_labels: [B*seq_len]
        temperature: τ2
        lambda_ga: Weight for global alignment loss (paper uses 0.5)
    
    Returns:
        loss: scalar
    """
    
    # Global alignment loss
    l_ga = global_alignment_loss(image_embeddings, text_embeddings, temperature)
    
    # MLM loss
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    l_mlm = criterion(mlm_logits, mlm_labels)
    
    # Combined loss (paper: L_joint = λ_GA * L_GA + L_MLM)
    loss = lambda_ga * l_ga + l_mlm
    
    return loss, {
        "loss_ga": l_ga.item(),
        "loss_mlm": l_mlm.item(),
        "total_loss": loss.item(),
    }




