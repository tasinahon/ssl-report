"""
Training Script for Stage 3: Reinforcement Learning
"""
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path
import argparse

from config import Config
from data_loader import get_dataloader
from stage3_reinforcement import build_stage3_model, PPOTrainer
from metrics import MetricsCalculator

def train_epoch(rl_model, ppo_trainer, dataloader, optimizer_policy, optimizer_value,
                device, epoch, writer, config):
    """Train for one epoch with PPO"""
    rl_model.train()
    
    total_policy_loss = 0
    total_value_loss = 0
    total_reward = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
        
        # PPO training step
        loss, metrics = ppo_trainer.train_step(batch)
        
        # Backward pass for policy
        optimizer_policy.zero_grad()
        optimizer_value.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            rl_model.multitask_model.report_generator.parameters(),
            config.STAGE1_CONFIG['gradient_clip']
        )
        torch.nn.utils.clip_grad_norm_(
            rl_model.value_network.parameters(),
            config.STAGE1_CONFIG['gradient_clip']
        )
        
        optimizer_policy.step()
        optimizer_value.step()
        
        # Update metrics
        total_policy_loss += metrics['policy_loss']
        total_value_loss += metrics['value_loss']
        total_reward += metrics['mean_reward']
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'reward': f"{metrics['mean_reward']:.4f}",
            'policy': f"{metrics['policy_loss']:.4f}",
            'value': f"{metrics['value_loss']:.4f}"
        })
        
        # Log to tensorboard
        global_step = epoch * len(dataloader) + batch_idx
        if batch_idx % config.STAGE3_CONFIG['log_interval'] == 0:
            for key, value in metrics.items():
                writer.add_scalar(f'train/{key}', value, global_step)
    
    avg_metrics = {
        'policy_loss': total_policy_loss / num_batches,
        'value_loss': total_value_loss / num_batches,
        'mean_reward': total_reward / num_batches,
    }
    
    return avg_metrics


@torch.no_grad()
def evaluate(rl_model, dataloader, device, epoch, writer, config, calculator):
    """Evaluate RL model"""
    rl_model.eval()
    
    all_generated = []
    all_references = []
    all_ml_preds = []
    all_ml_targets = []
    total_reward = 0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        # Move to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
        
        # Get predictions
        with torch.cuda.amp.autocast(enabled=config.MIXED_PRECISION):
            outputs = rl_model.multitask_model(batch, compute_all=False)
            
            # Get multilabel predictions
            if 'multilabel_logits' in outputs:
                all_ml_preds.append(torch.sigmoid(outputs['multilabel_logits']).cpu())
                all_ml_targets.append(batch['multilabel_vector'].cpu())
        
        # Generate reports
        if 'report' in batch:
            generated = rl_model.multitask_model.generate_report(batch['ecg_signal'])
            all_generated.extend(generated)
            all_references.extend(batch['report'])
        
        num_batches += 1
    
    # Compute generation metrics
    metrics = {}
    if len(all_generated) > 0:
        # Sample for speed
        sample_size = min(100, len(all_generated))
        gen_sample = all_generated[:sample_size]
        ref_sample = all_references[:sample_size]
        
        if len(all_ml_preds) > 0:
            ml_preds = torch.cat(all_ml_preds, dim=0)
            ml_targets = torch.cat(all_ml_targets, dim=0)
            
            ml_preds_sample = ml_preds[:sample_size]
            ml_targets_sample = ml_targets[:sample_size]
            
            gen_metrics = calculator.compute_generation_metrics(
                gen_sample, ref_sample,
                ml_preds_sample, ml_targets_sample
            )
            metrics = gen_metrics
    
    # Log to tensorboard
    for metric_name, metric_value in metrics.items():
        writer.add_scalar(f'val/{metric_name}', metric_value, epoch)
    
    return metrics


def main(args):
    # Set random seed
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    
    # Create directories
    Config.create_dirs()
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader = get_dataloader(
        split='train',
        batch_size=Config.STAGE3_CONFIG['batch_size'],
        shuffle=True
    )
    
    val_loader = get_dataloader(
        split='val',
        batch_size=Config.STAGE3_CONFIG['batch_size'],
        shuffle=False
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Build model
    print("Building model...")
    if not args.stage2_checkpoint:
        raise ValueError("Stage 2 checkpoint is required for Stage 3 training")
    
    rl_model = build_stage3_model(Config, args.stage2_checkpoint)
    rl_model = rl_model.to(Config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in rl_model.parameters())
    trainable_params = sum(p.numel() for p in rl_model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizers (separate for policy and value)
    optimizer_policy = optim.Adam(
        rl_model.multitask_model.report_generator.parameters(),
        lr=Config.STAGE3_CONFIG['learning_rate']
    )
    
    optimizer_value = optim.Adam(
        rl_model.value_network.parameters(),
        lr=Config.STAGE3_CONFIG['learning_rate']
    )
    
    # PPO trainer
    ppo_trainer = PPOTrainer(
        model=rl_model.multitask_model,
        value_network=rl_model.value_network,
        config=Config.STAGE3_CONFIG
    )
    
    # Metrics calculator
    calculator = MetricsCalculator()
    
    # Tensorboard writer
    writer = SummaryWriter(log_dir=Config.CHECKPOINT_DIR / "stage3" / "logs")
    
    # Training loop
    print("\nStarting RL training...")
    best_reward = float('-inf')
    
    for epoch in range(1, Config.STAGE3_CONFIG['num_epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{Config.STAGE3_CONFIG['num_epochs']}")
        print(f"{'='*50}")
        
        # Train
        train_metrics = train_epoch(
            rl_model, ppo_trainer, train_loader,
            optimizer_policy, optimizer_value,
            Config.DEVICE, epoch, writer, Config
        )
        
        print(f"Train Metrics:")
        for k, v in train_metrics.items():
            print(f"  {k}: {v:.4f}")
        
        # Evaluate
        val_metrics = evaluate(
            rl_model, val_loader, Config.DEVICE, epoch, writer, Config, calculator
        )
        
        print(f"\nVal Metrics:")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': rl_model.state_dict(),
            'optimizer_policy_state_dict': optimizer_policy.state_dict(),
            'optimizer_value_state_dict': optimizer_value.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
        }
        
        # Save latest
        torch.save(
            checkpoint,
            Config.CHECKPOINT_DIR / "stage3" / "latest.pt"
        )
        
        # Save best (based on reward)
        if train_metrics['mean_reward'] > best_reward:
            best_reward = train_metrics['mean_reward']
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage3" / "best.pt"
            )
            print(f"✓ Saved best model (reward: {train_metrics['mean_reward']:.4f})")
        
        # Save periodic checkpoint
        if epoch % 2 == 0:
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage3" / f"epoch_{epoch}.pt"
            )
    
    writer.close()
    print("\n" + "="*50)
    print("RL Training completed!")
    print(f"Best reward: {best_reward:.4f}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 3: Reinforcement Learning")
    parser.add_argument('--stage2_checkpoint', type=str, required=True,
                       help='Path to Stage 2 checkpoint')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    args = parser.parse_args()
    
    main(args)
