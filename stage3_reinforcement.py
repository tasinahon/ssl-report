"""
Stage 3: Reinforcement Learning Fine-tuning
Uses PPO to optimize for medical metrics

Fixed Implementation:
- Sampling-based generation with action logprobs
- Sequence-level value estimation (not per-token)
- Proper gradient flow through generator
- Consistent sequence-level reward computation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
from stage2_multitask import MultiTaskModel
from config import Config

class ValueNetwork(nn.Module):
    """Value network for PPO - estimates state value"""
    
    def __init__(self, input_dim: int):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: ECG embeddings (batch, embedding_dim)
        Returns:
            values: State values (batch, 1)
        """
        return self.network(features)


class RewardCalculator:
    """Calculate rewards based on medical metrics"""
    
    def __init__(self, 
                 alpha_bleu: float = 0.3,
                 beta_medical: float = 0.5,
                 gamma_clinical: float = 0.2):
        self.alpha = alpha_bleu
        self.beta = beta_medical
        self.gamma = gamma_clinical
        
        from metrics import compute_bleu, compute_medical_accuracy, compute_clinical_relevance
        self.compute_bleu = compute_bleu
        self.compute_medical_accuracy = compute_medical_accuracy
        self.compute_clinical_relevance = compute_clinical_relevance
    
    def calculate_reward(self,
                        generated_reports: List[str],
                        reference_reports: List[str],
                        predicted_scp: torch.Tensor,
                        true_scp: torch.Tensor) -> torch.Tensor:
        """
        Calculate combined reward
        
        Args:
            generated_reports: List of generated reports
            reference_reports: List of reference reports
            predicted_scp: Predicted SCP codes (batch, num_codes)
            true_scp: True SCP codes (batch, num_codes)
        
        Returns:
            rewards: (batch,)
        """
        batch_size = len(generated_reports)
        rewards = []
        
        for i in range(batch_size):
            # BLEU score
            bleu = self.compute_bleu([generated_reports[i]], [reference_reports[i]])
            
            # F1-micro score (better than accuracy - avoids negative class dominance)
            from sklearn.metrics import f1_score
            pred_binary = (predicted_scp[i].cpu().numpy() > 0.5).astype(int)
            true_binary = true_scp[i].cpu().numpy().astype(int)
            f1_micro = f1_score(true_binary, pred_binary, average='micro', zero_division=0)
            
            # Clinical relevance (semantic similarity + key term presence)
            clin_rel = self.compute_clinical_relevance(
                generated_reports[i],
                reference_reports[i]
            )
            
            # Combined reward (using F1-micro instead of accuracy)
            reward = self.alpha * bleu + self.beta * f1_micro + self.gamma * clin_rel
            rewards.append(reward)
        
        return torch.tensor(rewards, dtype=torch.float32)


class PPOTrainer:
    """
    PPO trainer for Stage 3
    
    Fixed implementation with:
    - Sampling-based generation (not greedy)
    - Sequence-level value estimation
    - Proper action logprob tracking
    """
    
    def __init__(self,
                 model: MultiTaskModel,
                 value_network: ValueNetwork,
                 config: dict):
        self.model = model
        self.value_network = value_network
        self.config = config
        
        self.clip_epsilon = config['clip_epsilon']
        self.ppo_epochs = config['ppo_epochs']
        self.value_loss_coef = config['value_loss_coef']
        self.entropy_coef = config['entropy_coef']
        self.gamma = config['gamma']
        self.gae_lambda = config['gae_lambda']
        self.temperature = config['temperature']
        
        # Initialize reward calculator
        self.reward_calculator = RewardCalculator()
    
    def generate_with_logprobs(self,
                              ecg_features: torch.Tensor,
                              max_length: int = 150) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        Generate reports with sampling and track action logprobs
        
        Args:
            ecg_features: ECG features (batch, seq_len, feature_dim)
            max_length: Maximum generation length
            
        Returns:
            generated_reports: List of generated report strings
            tokens: Generated token IDs (batch, gen_len)
            log_probs: Log probabilities of sampled actions (batch, gen_len)
        """
        batch_size = ecg_features.shape[0]
        device = ecg_features.device
        
        # Start with BOS token
        generated_tokens = torch.full(
            (batch_size, 1),
            self.model.report_generator.tokenizer.bos_token_id,
            dtype=torch.long,
            device=device
        )
        
        all_log_probs = []
        
        # Generate with sampling
        for step in range(max_length):
            # Get logits
            with torch.set_grad_enabled(True):  # Allow gradients for generator
                logits, _ = self.model.report_generator(
                    ecg_features=ecg_features,
                    input_ids=generated_tokens,
                    return_loss=False
                )
            
            # Get next token logits
            next_token_logits = logits[:, -1, :] / self.temperature
            
            # Sample from distribution (NOT argmax)
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Store log probability of sampled action
            log_prob = F.log_softmax(next_token_logits, dim=-1)
            sampled_log_prob = torch.gather(log_prob, dim=1, index=next_token)
            all_log_probs.append(sampled_log_prob)
            
            # Append to sequence
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            
            # Check for EOS
            if (next_token == self.model.report_generator.tokenizer.eos_token_id).all():
                break
        
        # Convert to strings
        generated_reports = self.model.report_generator.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        
        # Stack log probs
        log_probs = torch.cat(all_log_probs, dim=1)  # (batch, gen_len)
        
        return generated_reports, generated_tokens, log_probs
    
    def compute_policy_loss(self,
                           old_log_probs: torch.Tensor,
                           new_log_probs: torch.Tensor,
                           advantages: torch.Tensor,
                           mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute PPO policy loss with clipping (sequence-level)
        
        Args:
            old_log_probs: Old action log probs (batch, seq_len)
            new_log_probs: New action log probs (batch, seq_len)
            advantages: Advantages (batch,) - sequence-level
            mask: Optional mask for valid tokens (batch, seq_len)
        
        Returns:
            policy_loss: Scalar loss
            approx_kl: Approximate KL divergence for monitoring
        """
        # Sum log probs over sequence (get sequence-level log prob)
        if mask is not None:
            old_log_prob_sum = (old_log_probs * mask).sum(dim=1)
            new_log_prob_sum = (new_log_probs * mask).sum(dim=1)
        else:
            old_log_prob_sum = old_log_probs.sum(dim=1)
            new_log_prob_sum = new_log_probs.sum(dim=1)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Compute importance sampling ratio (sequence-level)
        ratio = torch.exp(new_log_prob_sum - old_log_prob_sum)
        
        # Clipped surrogate objective
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Approximate KL divergence for monitoring
        approx_kl = (old_log_prob_sum - new_log_prob_sum).mean()
        
        return policy_loss, approx_kl
    
    def train_step(self, batch: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        Single PPO training step with proper sampling and sequence-level optimization
        
        Args:
            batch: Dictionary with ECG signals and targets
        
        Returns:
            loss: Combined loss for backward pass
            metrics: Dictionary with training metrics
        """
        device = batch['ecg_signal'].device
        batch_size = batch['ecg_signal'].shape[0]
        
        # FIXED: Extract ECG features WITHOUT no_grad on generator path
        # Only freeze ECG encoder, not the full forward pass
        ecg_embedding, ecg_features = self.model.ecg_feature_extractor(batch['ecg_signal'])
        ecg_embedding = ecg_embedding.detach()  # Don't update encoder
        ecg_features = ecg_features.detach()    # Don't update encoder
        
        # Get predicted SCP codes for reward calculation
        with torch.no_grad():
            ml_logits = self.model.multilabel_classifier(ecg_embedding)
            predicted_scp = torch.sigmoid(ml_logits)
        
        # FIXED: Generate reports with SAMPLING and track action logprobs
        generated_reports, generated_tokens, old_log_probs = self.generate_with_logprobs(
            ecg_features=ecg_features,
            max_length=Config.STAGE2_CONFIG['max_report_length']
        )
        
        # Calculate sequence-level rewards
        rewards = self.reward_calculator.calculate_reward(
            generated_reports=generated_reports,
            reference_reports=batch['report'],
            predicted_scp=predicted_scp,
            true_scp=batch['multilabel_vector']
        ).to(device)
        
        # FIXED: Sequence-level value estimation
        with torch.no_grad():
            old_values = self.value_network(ecg_embedding).squeeze(-1)  # (batch,)
        
        # FIXED: Sequence-level advantage computation
        # For sequence-level rewards, advantage is simply: reward - value
        advantages = rewards - old_values  # (batch,)
        returns = rewards  # (batch,)
        
        # Create attention mask for valid tokens (ignore padding)
        pad_token_id = self.model.report_generator.tokenizer.pad_token_id
        attention_mask = (generated_tokens[:, 1:] != pad_token_id).float()  # Skip BOS
        
        # PPO update epochs
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        
        for ppo_epoch in range(self.ppo_epochs):
            # FIXED: Re-compute logprobs for SAME tokens with current policy
            with torch.set_grad_enabled(True):
                new_logits, _ = self.model.report_generator(
                    ecg_features=ecg_features,
                    input_ids=generated_tokens,
                    return_loss=False
                )
            
            # Get log probs for the sampled actions
            new_log_probs = F.log_softmax(new_logits[:, :-1, :], dim=-1)  # (batch, seq_len, vocab)
            new_log_probs = torch.gather(
                new_log_probs,
                dim=-1,
                index=generated_tokens[:, 1:].unsqueeze(-1)  # Skip BOS
            ).squeeze(-1)  # (batch, seq_len)
            
            # Compute entropy for exploration
            probs = F.softmax(new_logits[:, :-1, :], dim=-1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
            entropy = (entropy * attention_mask).sum() / attention_mask.sum()
            
            # Get new values
            new_values = self.value_network(ecg_embedding).squeeze(-1)  # (batch,)
            
            # FIXED: Compute sequence-level policy loss
            policy_loss, approx_kl = self.compute_policy_loss(
                old_log_probs=old_log_probs.detach(),
                new_log_probs=new_log_probs,
                advantages=advantages.detach(),
                mask=attention_mask
            )
            
            # Value loss (sequence-level)
            value_loss = F.mse_loss(new_values, returns.detach())
            
            # Combined loss
            loss = (policy_loss + 
                   self.value_loss_coef * value_loss - 
                   self.entropy_coef * entropy)
            
            # Note: Backward pass happens in training loop, not here
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
            total_approx_kl += approx_kl.item()
        
        metrics = {
            'policy_loss': total_policy_loss / self.ppo_epochs,
            'value_loss': total_value_loss / self.ppo_epochs,
            'entropy': total_entropy / self.ppo_epochs,
            'approx_kl': total_approx_kl / self.ppo_epochs,
            'mean_reward': rewards.mean().item(),
            'std_reward': rewards.std().item(),
            'mean_advantage': advantages.mean().item(),
            'mean_value': old_values.mean().item()
        }
        
        return loss, metrics


class RLModel(nn.Module):
    """Complete RL model combining multi-task model and value network"""
    
    def __init__(self, multitask_model: MultiTaskModel):
        super().__init__()
        
        self.multitask_model = multitask_model
        self.value_network = ValueNetwork(
            input_dim=multitask_model.ecg_feature_extractor.encoder.embedding_dim
        )
    
    def forward(self, batch: Dict) -> Dict:
        """Forward pass through both networks"""
        # Get predictions from multi-task model
        outputs = self.multitask_model(batch, compute_all=False)
        
        # Get value estimates
        values = self.value_network(outputs['ecg_embedding'])
        outputs['values'] = values
        
        return outputs


def build_stage3_model(config, stage2_checkpoint: str) -> RLModel:
    """Build Stage 3 model from Stage 2 checkpoint"""
    
    from stage2_multitask import build_stage2_model
    
    # Load Stage 2 model
    print(f"Loading Stage 2 checkpoint: {stage2_checkpoint}")
    stage2_model = build_stage2_model(config)
    checkpoint = torch.load(stage2_checkpoint, map_location='cpu')
    stage2_model.load_state_dict(checkpoint['model_state_dict'])
    
    # Build RL model
    rl_model = RLModel(stage2_model)
    
    return rl_model


if __name__ == "__main__":
    from config import Config
    from stage2_multitask import build_stage2_model
    
    print("Testing Stage 3 RL Model...")
    
    # Build base model (Stage 2)
    stage2_model = build_stage2_model(Config)
    stage2_model = stage2_model.to(Config.DEVICE)
    
    # Build RL model
    rl_model = RLModel(stage2_model)
    rl_model = rl_model.to(Config.DEVICE)
    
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
    
    # Test PPO trainer
    trainer = PPOTrainer(
        model=stage2_model,
        value_network=rl_model.value_network,
        config=Config.STAGE3_CONFIG
    )
    
    print("\nTesting PPO training step...")
    # Note: This would actually update model in real training
    loss, metrics = trainer.train_step(batch)
    
    print(f"\nLoss: {loss.item():.4f}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in rl_model.parameters())
    trainable_params = sum(p.numel() for p in rl_model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nStage 3 RL model test successful!")
