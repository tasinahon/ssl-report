"""
Stage 1: ECG-Text Contrastive Learning (CLIP-style)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from ecg_encoder import ECGEncoder
from text_encoder import TextEncoder

class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for ECG-Text alignment
    Similar to CLIP's InfoNCE loss
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, ecg_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            ecg_embeddings: (batch, embedding_dim), L2 normalized
            text_embeddings: (batch, embedding_dim), L2 normalized
            
        Returns:
            loss: scalar loss
            metrics: dict with accuracy and other metrics
        """
        batch_size = ecg_embeddings.shape[0]
        device = ecg_embeddings.device
        
        # Compute similarity matrix
        # logits[i, j] = similarity between ecg_i and text_j
        logits = torch.matmul(ecg_embeddings, text_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positive pairs
        labels = torch.arange(batch_size, device=device)
        
        # Symmetric loss: ECG->Text and Text->ECG
        loss_ecg_to_text = F.cross_entropy(logits, labels)
        loss_text_to_ecg = F.cross_entropy(logits.T, labels)
        loss = (loss_ecg_to_text + loss_text_to_ecg) / 2
        
        # Compute accuracy
        with torch.no_grad():
            # ECG to Text accuracy
            ecg_to_text_acc = (logits.argmax(dim=1) == labels).float().mean()
            
            # Text to ECG accuracy
            text_to_ecg_acc = (logits.T.argmax(dim=1) == labels).float().mean()
            
            acc = (ecg_to_text_acc + text_to_ecg_acc) / 2
        
        metrics = {
            'loss': loss.item(),
            'loss_ecg_to_text': loss_ecg_to_text.item(),
            'loss_text_to_ecg': loss_text_to_ecg.item(),
            'accuracy': acc.item(),
            'ecg_to_text_acc': ecg_to_text_acc.item(),
            'text_to_ecg_acc': text_to_ecg_acc.item(),
        }
        
        return loss, metrics


class ECGTextContrastiveModel(nn.Module):
    """
    Complete model for Stage 1: Contrastive pre-training
    Aligns ECG signals with their corresponding text reports
    """
    
    def __init__(self,
                 ecg_encoder: ECGEncoder,
                 text_encoder: TextEncoder,
                 temperature: float = 0.07):
        super().__init__()
        
        self.ecg_encoder = ecg_encoder
        self.text_encoder = text_encoder
        self.criterion = ContrastiveLoss(temperature=temperature)
        
        # Check embedding dimensions match
        assert ecg_encoder.embedding_dim == text_encoder.embedding_dim, \
            "ECG and text embedding dimensions must match"
    
    def forward(self, batch: dict) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            batch: dict with 'ecg_signal', 'report'
            
        Returns:
            loss: scalar loss
            metrics: dict with metrics
        """
        # Encode ECG
        ecg_embeddings = self.ecg_encoder(batch['ecg_signal'])
        
        # Tokenize and encode text
        device = ecg_embeddings.device
        tokens = self.text_encoder.tokenize(batch['report'])
        tokens = {k: v.to(device) for k, v in tokens.items()}
        
        text_embeddings = self.text_encoder(
            input_ids=tokens['input_ids'],
            attention_mask=tokens['attention_mask']
        )
        
        # Compute contrastive loss
        loss, metrics = self.criterion(ecg_embeddings, text_embeddings)
        
        return loss, metrics
    
    def encode_ecg(self, ecg_signal: torch.Tensor) -> torch.Tensor:
        """Encode ECG signal to embedding"""
        return self.ecg_encoder(ecg_signal)
    
    def encode_text(self, texts: list, device: torch.device) -> torch.Tensor:
        """Encode text to embedding"""
        return self.text_encoder.encode_texts(texts, device)
    
    def compute_similarity(self, ecg_signal: torch.Tensor, texts: list) -> torch.Tensor:
        """
        Compute similarity between ECG and texts
        
        Returns:
            similarities: (batch_ecg, batch_text)
        """
        device = ecg_signal.device
        
        with torch.no_grad():
            ecg_emb = self.encode_ecg(ecg_signal)
            text_emb = self.encode_text(texts, device)
            
            # Compute cosine similarity
            similarities = torch.matmul(ecg_emb, text_emb.T)
        
        return similarities


def build_stage1_model(config) -> ECGTextContrastiveModel:
    """Build Stage 1 model from config"""
    
    # Build ECG encoder
    ecg_encoder = ECGEncoder(
        num_leads=config.NUM_LEADS,
        embedding_dim=config.ECG_EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT
    )
    
    # Build text encoder
    text_encoder = TextEncoder(
        model_name=config.TEXT_MODEL_NAME,
        embedding_dim=config.TEXT_EMBEDDING_DIM,
        max_length=config.MAX_TEXT_LENGTH,
        freeze_bert=False
    )
    
    # Build contrastive model
    model = ECGTextContrastiveModel(
        ecg_encoder=ecg_encoder,
        text_encoder=text_encoder,
        temperature=config.STAGE1_CONFIG['temperature']
    )
    
    return model


if __name__ == "__main__":
    from config import Config
    
    print("Testing Stage 1 Contrastive Model...")
    
    # Build model
    model = build_stage1_model(Config)
    model = model.to(Config.DEVICE)
    
    # Create dummy batch
    batch_size = 4
    batch = {
        'ecg_signal': torch.randn(batch_size, 12, 5000).to(Config.DEVICE),
        'report': [
            "65-year-old Male. Heart rate: 72 bpm. Normal ECG.",
            "55-year-old Female. Heart rate: 105 bpm. ST elevation.",
            "72-year-old Male. Heart rate: 48 bpm. AV block.",
            "60-year-old Female. Heart rate: 80 bpm. LVH."
        ]
    }
    
    # Forward pass
    loss, metrics = model(batch)
    
    print(f"\nLoss: {loss.item():.4f}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test similarity computation
    similarities = model.compute_similarity(
        batch['ecg_signal'][:2],
        batch['report']
    )
    print(f"\nSimilarity matrix shape: {similarities.shape}")
    print(f"Similarity matrix:\n{similarities}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nStage 1 model test successful!")
