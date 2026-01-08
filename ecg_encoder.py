"""
ECG Signal Encoder using ResNet + Transformer architecture
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional

class ResidualBlock1D(nn.Module):
    """1D Residual Block for ECG signals"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, 
                               stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, 
                               stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetBackbone(nn.Module):
    """ResNet-like backbone for ECG feature extraction"""
    
    def __init__(self, num_leads: int = 12):
        super().__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv1d(num_leads, 64, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2)
        
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(ResidualBlock1D(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, 1))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x: (batch, 12, 5000)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        
        out = self.layer1(out)  # (batch, 64, ~625)
        out = self.layer2(out)  # (batch, 128, ~312)
        out = self.layer3(out)  # (batch, 256, ~156)
        out = self.layer4(out)  # (batch, 512, ~78)
        
        return out  # (batch, 512, seq_len)


class TransformerEncoder(nn.Module):
    """Transformer encoder for sequence modeling"""
    
    def __init__(self, d_model: int, nhead: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask: Optional[torch.Tensor] = None):
        # x: (batch, seq_len, d_model)
        out = self.transformer(x, src_key_padding_mask=mask)
        out = self.norm(out)
        return out


class ECGEncoder(nn.Module):
    """
    Complete ECG Encoder: ResNet backbone + Transformer + Projection
    Outputs a fixed-dimensional embedding for contrastive learning
    """
    
    def __init__(self, 
                 num_leads: int = 12,
                 embedding_dim: int = 512,
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        # CNN backbone for feature extraction
        self.backbone = ResNetBackbone(num_leads=num_leads)
        
        # Project CNN features to transformer dimension
        self.feature_proj = nn.Linear(512, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, hidden_dim))
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            d_model=hidden_dim,
            nhead=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )
        
        # Global pooling
        self.pooling = nn.AdaptiveAvgPool1d(1)
        
        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        Args:
            x: ECG signal (batch, 12, 5000)
            return_features: If True, return intermediate features too
            
        Returns:
            embedding: (batch, embedding_dim)
            features: (batch, seq_len, hidden_dim) if return_features=True
        """
        batch_size = x.shape[0]
        
        # Extract CNN features
        cnn_features = self.backbone(x)  # (batch, 512, seq_len)
        
        # Reshape for transformer: (batch, seq_len, 512)
        cnn_features = rearrange(cnn_features, 'b c l -> b l c')
        
        # Project to hidden dim
        features = self.feature_proj(cnn_features)  # (batch, seq_len, hidden_dim)
        
        # Add positional encoding (truncate or pad if needed)
        seq_len = features.shape[1]
        if seq_len <= self.pos_encoding.shape[1]:
            pos_enc = self.pos_encoding[:, :seq_len, :]
        else:
            # Interpolate positional encoding if sequence is longer
            pos_enc = F.interpolate(
                self.pos_encoding.permute(0, 2, 1), 
                size=seq_len, 
                mode='linear'
            ).permute(0, 2, 1)
        
        features = features + pos_enc
        
        # Apply transformer
        encoded = self.transformer(features)  # (batch, seq_len, hidden_dim)
        
        # Global average pooling
        pooled = encoded.mean(dim=1)  # (batch, hidden_dim)
        
        # Project to embedding space
        embedding = self.projection(pooled)  # (batch, embedding_dim)
        embedding = self.norm(embedding)
        
        # L2 normalize for contrastive learning
        embedding = F.normalize(embedding, p=2, dim=-1)
        
        if return_features:
            return embedding, encoded
        return embedding


class ECGFeatureExtractor(nn.Module):
    """
    ECG Feature Extractor for Stage 2 (multi-task learning)
    Can use pre-trained ECG encoder and extract rich features
    """
    
    def __init__(self, ecg_encoder: ECGEncoder, freeze: bool = False):
        super().__init__()
        
        self.encoder = ecg_encoder
        
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
    def forward(self, x: torch.Tensor):
        """
        Returns:
            embedding: Global embedding (batch, embedding_dim)
            features: Sequence features (batch, seq_len, hidden_dim)
        """
        with torch.set_grad_enabled(not self._is_frozen()):
            embedding, features = self.encoder(x, return_features=True)
        
        return embedding, features
    
    def _is_frozen(self):
        return not next(self.encoder.parameters()).requires_grad


if __name__ == "__main__":
    # Test ECG encoder
    print("Testing ECG Encoder...")
    
    model = ECGEncoder(
        num_leads=12,
        embedding_dim=512,
        hidden_dim=512,
        num_heads=8,
        num_layers=4
    )
    
    # Create dummy input
    batch_size = 4
    x = torch.randn(batch_size, 12, 5000)
    
    # Test forward pass
    embedding = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output embedding shape: {embedding.shape}")
    
    # Test with features
    embedding, features = model(x, return_features=True)
    print(f"Features shape: {features.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nECG Encoder test successful!")
