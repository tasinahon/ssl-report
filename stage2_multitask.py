"""
Stage 2: Multi-Task Co-Training
Combines: Classification, Regression, and Report Generation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from ecg_encoder import ECGEncoder, ECGFeatureExtractor
from config import Config

class CrossAttention(nn.Module):
    """Cross-attention mechanism for attending to ECG features"""
    
    def __init__(self, query_dim: int, key_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        assert self.head_dim * num_heads == query_dim
        
        self.query_proj = nn.Linear(query_dim, query_dim)
        self.key_proj = nn.Linear(key_dim, query_dim)
        self.value_proj = nn.Linear(key_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(query_dim)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None):
        """
        Args:
            query: (batch, tgt_len, query_dim)
            key: (batch, src_len, key_dim)
            value: (batch, src_len, key_dim)
            key_padding_mask: (batch, src_len)
        """
        batch_size = query.shape[0]
        
        # Project and reshape
        Q = self.query_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)
        
        # Output projection
        output = self.out_proj(attn_output)
        output = self.dropout(output)
        
        # Residual connection and layer norm
        output = self.norm(query + output)
        
        return output, attn_weights


class DiagnosisClassifier(nn.Module):
    """Classifier for primary diagnostic classes"""
    
    def __init__(self, input_dim: int, num_classes: int = 5):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class MultiLabelClassifier(nn.Module):
    """Multi-label classifier for SCP codes"""
    
    def __init__(self, input_dim: int, num_labels: int = 71):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_labels)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class NumericRegressor(nn.Module):
    """Regressor for numeric measurements"""
    
    def __init__(self, input_dim: int, num_targets: int = 7):
        super().__init__()
        
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_targets)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.regressor(features)


class ReportGenerator(nn.Module):
    """
    Report generation with cross-attention to ECG features
    Uses GPT-2 as the base language model
    """
    
    def __init__(self, 
                 ecg_feature_dim: int = 512,
                 num_heads: int = 8,
                 max_length: int = 150,
                 freeze_gpt2: bool = False,
                 freeze_gpt2_layers: int = None):
        super().__init__()
        
        self.max_length = max_length
        
        # Load GPT-2 tokenizer and model
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize GPT-2 model
        config = GPT2Config.from_pretrained('gpt2')
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2', config=config)
        
        # Hidden dimension from GPT-2
        self.hidden_dim = config.n_embd  # 768
        
        # Cross-attention layers to ECG features
        self.ecg_cross_attention = CrossAttention(
            query_dim=self.hidden_dim,
            key_dim=ecg_feature_dim,
            num_heads=num_heads
        )
        
        # Additional cross-attention modules for each GPT-2 layer
        self.num_layers = config.n_layer
        self.cross_attn_layers = nn.ModuleList([
            CrossAttention(
                query_dim=self.hidden_dim,
                key_dim=ecg_feature_dim,
                num_heads=num_heads
            ) for _ in range(self.num_layers)
        ])
        
        # Freeze GPT-2 layers if requested
        if freeze_gpt2:
            print(f"Freezing all GPT-2 parameters...")
            for param in self.gpt2.parameters():
                param.requires_grad = False
        elif freeze_gpt2_layers is not None:
            print(f"Freezing first {freeze_gpt2_layers} GPT-2 layers...")
            # Freeze embeddings
            for param in self.gpt2.transformer.wte.parameters():
                param.requires_grad = False
            for param in self.gpt2.transformer.wpe.parameters():
                param.requires_grad = False
            # Freeze first N layers
            for i in range(min(freeze_gpt2_layers, self.num_layers)):
                for param in self.gpt2.transformer.h[i].parameters():
                    param.requires_grad = False
        
    def forward(self, 
                ecg_features: torch.Tensor,
                input_ids: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,
                return_loss: bool = True):
        """
        Args:
            ecg_features: (batch, seq_len, feature_dim)
            input_ids: (batch, text_len) - tokenized report
            labels: (batch, text_len) - for teacher forcing
            return_loss: Whether to return loss
        """
        batch_size = ecg_features.shape[0]
        device = ecg_features.device
        
        if input_ids is None:
            # Generation mode - start with BOS token
            input_ids = torch.full(
                (batch_size, 1), 
                self.tokenizer.bos_token_id,
                dtype=torch.long,
                device=device
            )
        
        # Get GPT-2 embeddings
        inputs_embeds = self.gpt2.transformer.wte(input_ids)
        position_ids = torch.arange(0, input_ids.shape[1], device=device).unsqueeze(0)
        position_embeds = self.gpt2.transformer.wpe(position_ids)
        
        hidden_states = inputs_embeds + position_embeds
        
        # Create causal attention mask for GPT-2
        seq_len = input_ids.shape[1]
        # GPT-2 uses 4D mask: (batch, 1, 1, seq_len)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
        causal_mask = causal_mask.view(1, 1, seq_len, seq_len)
        # Convert to additive mask (0 for attend, -inf for mask)
        attention_mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=hidden_states.dtype)
        attention_mask.masked_fill_(~causal_mask, float('-inf'))
        
        # Pass through GPT-2 layers with cross-attention
        for i, (block, cross_attn) in enumerate(zip(self.gpt2.transformer.h, self.cross_attn_layers)):
            # Self-attention in GPT-2 with causal mask
            hidden_states = block(hidden_states, attention_mask=attention_mask)[0]
            
            # Cross-attention to ECG features
            hidden_states, _ = cross_attn(
                query=hidden_states,
                key=ecg_features,
                value=ecg_features
            )
        
        # Final layer norm
        hidden_states = self.gpt2.transformer.ln_f(hidden_states)
        
        # Language modeling head
        lm_logits = self.gpt2.lm_head(hidden_states)
        
        # Compute loss if labels provided
        loss = None
        if return_loss and labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=self.tokenizer.pad_token_id
            )
        
        return lm_logits, loss
    
    def generate(self, 
                 ecg_features: torch.Tensor,
                 max_length: Optional[int] = None,
                 num_beams: int = 4,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 top_p: float = 0.9) -> list:
        """
        Generate reports from ECG features
        Uses beam search if num_beams > 1, otherwise greedy/sampling
        
        Returns:
            List of generated report strings
        """
        batch_size = ecg_features.shape[0]
        device = ecg_features.device
        max_length = max_length or self.max_length
        
        if num_beams > 1:
            # Beam search
            return self._beam_search_generate(
                ecg_features=ecg_features,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature
            )
        else:
            # Greedy or sampling decoding
            return self._greedy_generate(
                ecg_features=ecg_features,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )
    
    def _greedy_generate(self,
                        ecg_features: torch.Tensor,
                        max_length: int,
                        temperature: float,
                        top_k: int,
                        top_p: float) -> list:
        """Greedy/sampling decoding"""
        batch_size = ecg_features.shape[0]
        device = ecg_features.device
        
        # Start with BOS token
        generated = torch.full(
            (batch_size, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=device
        )
        
        for _ in range(max_length):
            # Get logits
            logits, _ = self.forward(
                ecg_features=ecg_features,
                input_ids=generated,
                return_loss=False
            )
            
            # Get next token logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample or take argmax
            if temperature > 0:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append to sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check if all sequences have generated EOS
            if (next_token == self.tokenizer.eos_token_id).all():
                break
        
        # Decode to text
        reports = [
            self.tokenizer.decode(gen, skip_special_tokens=True)
            for gen in generated
        ]
        
        return reports
    
    def _beam_search_generate(self,
                             ecg_features: torch.Tensor,
                             max_length: int,
                             num_beams: int,
                             temperature: float) -> list:
        """Beam search decoding"""
        batch_size = ecg_features.shape[0]
        device = ecg_features.device
        vocab_size = len(self.tokenizer)
        
        # Expand ECG features for beam search
        ecg_features_expanded = ecg_features.unsqueeze(1).repeat(1, num_beams, 1, 1)
        ecg_features_expanded = ecg_features_expanded.view(batch_size * num_beams, *ecg_features.shape[1:])
        
        # Start with BOS token
        generated = torch.full(
            (batch_size * num_beams, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=device
        )
        
        # Beam scores
        beam_scores = torch.zeros((batch_size, num_beams), device=device)
        beam_scores[:, 1:] = float('-inf')  # Only first beam is active initially
        beam_scores = beam_scores.view(-1)
        
        # Track if beams are done
        done = torch.zeros(batch_size * num_beams, dtype=torch.bool, device=device)
        
        for step in range(max_length):
            # Get logits for all beams
            logits, _ = self.forward(
                ecg_features=ecg_features_expanded,
                input_ids=generated,
                return_loss=False
            )
            
            # Get next token logits
            next_token_logits = logits[:, -1, :] / temperature
            next_token_scores = F.log_softmax(next_token_logits, dim=-1)
            
            # Add beam scores
            next_token_scores = next_token_scores + beam_scores.unsqueeze(-1)
            
            # Reshape for beam selection
            next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)
            
            # Select top 2*num_beams tokens
            next_scores, next_tokens = torch.topk(next_token_scores, 2 * num_beams, dim=1)
            
            # Process each sample in batch
            next_batch_beam = []
            for batch_idx in range(batch_size):
                # Track best beams for this sample
                next_sent_beam = []
                
                for beam_token_rank, (token_score, token_id) in enumerate(zip(next_scores[batch_idx], next_tokens[batch_idx])):
                    # Get beam and token IDs
                    beam_id = token_id // vocab_size
                    token_id = token_id % vocab_size
                    
                    # Add to next beam if not done
                    effective_beam_id = batch_idx * num_beams + beam_id
                    if not done[effective_beam_id]:
                        next_sent_beam.append((token_score, token_id, effective_beam_id))
                    
                    if len(next_sent_beam) == num_beams:
                        break
                
                next_batch_beam.extend(next_sent_beam)
            
            # Update beams
            beam_scores = torch.tensor([x[0] for x in next_batch_beam], device=device)
            beam_tokens = torch.tensor([x[1] for x in next_batch_beam], dtype=torch.long, device=device)
            beam_idx = torch.tensor([x[2] for x in next_batch_beam], dtype=torch.long, device=device)
            
            # Append tokens to beams
            generated = torch.cat([generated[beam_idx], beam_tokens.unsqueeze(-1)], dim=-1)
            
            # Mark done beams
            done = beam_tokens == self.tokenizer.eos_token_id
            
            # Stop if all beams are done
            if done.all():
                break
        
        # Select best beam for each sample
        beam_scores = beam_scores.view(batch_size, num_beams)
        best_beam_ids = beam_scores.argmax(dim=-1)
        
        # Extract best sequences
        best_sequences = []
        for batch_idx in range(batch_size):
            best_beam_idx = batch_idx * num_beams + best_beam_ids[batch_idx]
            best_sequences.append(generated[best_beam_idx])
        
        # Decode to text
        reports = [
            self.tokenizer.decode(seq, skip_special_tokens=True)
            for seq in best_sequences
        ]
        
        return reports


class MultiTaskModel(nn.Module):
    """
    Complete Stage 2 model with multi-task learning:
    1. Diagnosis classification
    2. Multi-label SCP code prediction
    3. Numeric regression
    4. Report generation
    """
    
    def __init__(self,
                 ecg_encoder: ECGEncoder,
                 freeze_encoder: bool = False):
        super().__init__()
        
        # ECG feature extractor
        self.ecg_feature_extractor = ECGFeatureExtractor(
            ecg_encoder=ecg_encoder,
            freeze=freeze_encoder
        )
        
        embedding_dim = ecg_encoder.embedding_dim
        hidden_dim = ecg_encoder.projection[0].in_features  # Get hidden dim from encoder
        
        # Task heads
        self.diagnosis_classifier = DiagnosisClassifier(
            input_dim=embedding_dim,
            num_classes=Config.NUM_DIAGNOSTIC_CLASSES
        )
        
        self.multilabel_classifier = MultiLabelClassifier(
            input_dim=embedding_dim,
            num_labels=Config.NUM_SCP_CODES
        )
        
        self.numeric_regressor = NumericRegressor(
            input_dim=embedding_dim,
            num_targets=Config.NUM_REGRESSION_TARGETS
        )
        
        self.report_generator = ReportGenerator(
            ecg_feature_dim=hidden_dim,
            max_length=Config.STAGE2_CONFIG['max_report_length']
        )
    
    def forward(self, batch: Dict, compute_all: bool = True) -> Dict:
        """
        Args:
            batch: Dictionary with ECG signals and targets
            compute_all: Whether to compute all tasks
        
        Returns:
            Dictionary with predictions and losses
        """
        device = batch['ecg_signal'].device
        
        # Extract ECG features
        ecg_embedding, ecg_features = self.ecg_feature_extractor(batch['ecg_signal'])
        
        outputs = {
            'ecg_embedding': ecg_embedding,
            'ecg_features': ecg_features
        }
        
        # Diagnosis classification
        if 'diagnostic_label' in batch:
            diag_logits = self.diagnosis_classifier(ecg_embedding)
            diag_loss = F.cross_entropy(diag_logits, batch['diagnostic_label'])
            outputs['diagnosis_logits'] = diag_logits
            outputs['diagnosis_loss'] = diag_loss
        
        # Multi-label classification
        if 'multilabel_vector' in batch:
            ml_logits = self.multilabel_classifier(ecg_embedding)
            ml_loss = F.binary_cross_entropy_with_logits(
                ml_logits, 
                batch['multilabel_vector']
            )
            outputs['multilabel_logits'] = ml_logits
            outputs['multilabel_loss'] = ml_loss
        
        # Numeric regression
        if 'numeric_targets' in batch:
            numeric_pred = self.numeric_regressor(ecg_embedding)
            # Mask out zero targets (missing values)
            mask = (batch['numeric_targets'] != 0).float()
            numeric_loss = F.mse_loss(
                numeric_pred * mask,
                batch['numeric_targets'] * mask,
                reduction='sum'
            ) / (mask.sum() + 1e-8)
            outputs['numeric_predictions'] = numeric_pred
            outputs['numeric_loss'] = numeric_loss
        
        # Report generation
        if 'report' in batch and compute_all:
            # Tokenize reports
            tokenized = self.report_generator.tokenizer(
                batch['report'],
                padding=True,
                truncation=True,
                max_length=Config.STAGE2_CONFIG['max_report_length'],
                return_tensors='pt'
            )
            input_ids = tokenized['input_ids'].to(device)
            
            # Forward through generator
            lm_logits, gen_loss = self.report_generator(
                ecg_features=ecg_features,
                input_ids=input_ids,
                labels=input_ids,
                return_loss=True
            )
            
            outputs['generation_logits'] = lm_logits
            outputs['generation_loss'] = gen_loss
        
        return outputs
    
    def generate_report(self, ecg_signal: torch.Tensor, num_beams: int = 4) -> list:
        """Generate report from ECG signal"""
        with torch.no_grad():
            ecg_embedding, ecg_features = self.ecg_feature_extractor(ecg_signal)
            reports = self.report_generator.generate(
                ecg_features=ecg_features,
                num_beams=num_beams
            )
        return reports


def build_stage2_model(config, stage1_checkpoint: Optional[str] = None) -> MultiTaskModel:
    """Build Stage 2 model, optionally loading Stage 1 weights"""
    
    # Build ECG encoder
    from stage1_contrastive import build_stage1_model
    
    if stage1_checkpoint:
        # Load pre-trained encoder from Stage 1
        print(f"Loading Stage 1 checkpoint: {stage1_checkpoint}")
        stage1_model = build_stage1_model(config)
        checkpoint = torch.load(stage1_checkpoint, map_location='cpu')
        stage1_model.load_state_dict(checkpoint['model_state_dict'])
        ecg_encoder = stage1_model.ecg_encoder
    else:
        # Initialize from scratch
        from ecg_encoder import ECGEncoder
        ecg_encoder = ECGEncoder(
            num_leads=config.NUM_LEADS,
            embedding_dim=config.ECG_EMBEDDING_DIM,
            hidden_dim=config.HIDDEN_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT
        )
    
    # Build multi-task model
    model = MultiTaskModel(
        ecg_encoder=ecg_encoder,
        freeze_encoder=config.STAGE2_CONFIG['freeze_ecg_encoder']
    )
    
    return model


if __name__ == "__main__":
    from config import Config
    
    print("Testing Stage 2 Multi-Task Model...")
    
    # Build model
    model = build_stage2_model(Config)
    model = model.to(Config.DEVICE)
    
    # Create dummy batch
    batch_size = 2
    batch = {
        'ecg_signal': torch.randn(batch_size, 12, 5000).to(Config.DEVICE),
        'diagnostic_label': torch.randint(0, 5, (batch_size,)).to(Config.DEVICE),
        'multilabel_vector': torch.rand(batch_size, 71).to(Config.DEVICE),
        'numeric_targets': torch.randn(batch_size, 7).to(Config.DEVICE),
        'report': [
            "65-year-old Male. Heart rate: 72 bpm. Normal ECG.",
            "55-year-old Female. Heart rate: 105 bpm. ST elevation."
        ]
    }
    
    # Forward pass
    outputs = model(batch)
    
    print("\nOutputs:")
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape if v.ndim > 0 else 'scalar'}")
        else:
            print(f"  {k}: {type(v)}")
    
    print("\nLosses:")
    for k in ['diagnosis_loss', 'multilabel_loss', 'numeric_loss', 'generation_loss']:
        if k in outputs:
            print(f"  {k}: {outputs[k].item():.4f}")
    
    # Test generation
    print("\nTesting report generation...")
    reports = model.generate_report(batch['ecg_signal'])
    print(f"Generated {len(reports)} reports")
    print(f"Sample: {reports[0][:100]}...")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nStage 2 model test successful!")
