"""
Text Encoder using Pre-trained Clinical BERT
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from typing import Optional, List

class TextEncoder(nn.Module):
    """
    Text encoder using pre-trained BERT model
    Projects text to same embedding space as ECG for contrastive learning
    """
    
    def __init__(self, 
                 model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 embedding_dim: int = 512,
                 max_length: int = 256,
                 freeze_bert: bool = False):
        super().__init__()
        
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        
        # Load pre-trained tokenizer and model
        print(f"Loading text encoder: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, use_safetensors=True)
        
        # Get BERT hidden size
        self.hidden_size = self.bert.config.hidden_size
        
        # Optionally freeze BERT
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, embedding_dim)
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(embedding_dim)
    
    def tokenize(self, texts: List[str]) -> dict:
        """Tokenize texts"""
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                return_features: bool = False):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            return_features: If True, return sequence features too
            
        Returns:
            embedding: (batch, embedding_dim)
            features: (batch, seq_len, hidden_size) if return_features=True
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_size)
        
        # Project to embedding space
        embedding = self.projection(cls_output)  # (batch, embedding_dim)
        embedding = self.norm(embedding)
        
        # L2 normalize for contrastive learning
        embedding = F.normalize(embedding, p=2, dim=-1)
        
        if return_features:
            return embedding, outputs.last_hidden_state
        return embedding
    
    def encode_texts(self, texts: List[str], device: torch.device):
        """Convenience method to encode texts directly"""
        tokens = self.tokenize(texts)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        
        with torch.no_grad():
            embeddings = self.forward(
                input_ids=tokens['input_ids'],
                attention_mask=tokens['attention_mask']
            )
        
        return embeddings


class TextFeatureExtractor(nn.Module):
    """
    Text Feature Extractor for Stage 2
    Can use pre-trained text encoder and extract rich features
    """
    
    def __init__(self, text_encoder: TextEncoder, freeze: bool = False):
        super().__init__()
        
        self.encoder = text_encoder
        
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """
        Returns:
            embedding: Global embedding (batch, embedding_dim)
            features: Sequence features (batch, seq_len, hidden_size)
        """
        with torch.set_grad_enabled(not self._is_frozen()):
            embedding, features = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_features=True
            )
        
        return embedding, features
    
    def _is_frozen(self):
        return not next(self.encoder.parameters()).requires_grad


if __name__ == "__main__":
    # Test text encoder
    print("Testing Text Encoder...")
    
    model = TextEncoder(
        model_name="emilyalsentzer/Bio_ClinicalBERT",
        embedding_dim=512,
        max_length=256
    )
    
    # Create dummy texts
    texts = [
        "65-year-old Male. Heart rate: 72 bpm (normal sinus rhythm). Findings: Normal ECG.",
        "55-year-old Female. Heart rate: 105 bpm (tachycardia). Findings: ST segment elevation, possible myocardial infarction.",
        "72-year-old Male. Heart rate: 48 bpm (bradycardia). Findings: First degree AV block.",
        "60-year-old Female. Heart rate: 80 bpm (normal sinus rhythm). Findings: Left ventricular hypertrophy."
    ]
    
    # Tokenize
    tokens = model.tokenize(texts)
    print(f"\nTokenized input_ids shape: {tokens['input_ids'].shape}")
    print(f"Tokenized attention_mask shape: {tokens['attention_mask'].shape}")
    
    # Test forward pass
    embedding = model(
        input_ids=tokens['input_ids'],
        attention_mask=tokens['attention_mask']
    )
    print(f"Output embedding shape: {embedding.shape}")
    
    # Test with features
    embedding, features = model(
        input_ids=tokens['input_ids'],
        attention_mask=tokens['attention_mask'],
        return_features=True
    )
    print(f"Features shape: {features.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nText Encoder test successful!")
