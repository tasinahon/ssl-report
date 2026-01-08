"""
Training Script for Stage 2: Multi-Task Learning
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
from stage2_multitask import build_stage2_model
from metrics import MetricsCalculator

def train_epoch(model, dataloader, optimizer, scaler, device, epoch, writer, config, calculator):
    """Train for one epoch"""
    model.train()
    
    total_losses = {
        'total': 0, 'diagnosis': 0, 'multilabel': 0, 
        'numeric': 0, 'generation': 0
    }
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
        
        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(enabled=config.MIXED_PRECISION):
            outputs = model(batch, compute_all=True)
            
            # Compute weighted loss
            loss = 0
            if 'diagnosis_loss' in outputs:
                loss += config.STAGE2_CONFIG['diagnosis_weight'] * outputs['diagnosis_loss']
                total_losses['diagnosis'] += outputs['diagnosis_loss'].item()
            
            if 'multilabel_loss' in outputs:
                loss += config.STAGE2_CONFIG['multilabel_weight'] * outputs['multilabel_loss']
                total_losses['multilabel'] += outputs['multilabel_loss'].item()
            
            if 'numeric_loss' in outputs:
                loss += config.STAGE2_CONFIG['regression_weight'] * outputs['numeric_loss']
                total_losses['numeric'] += outputs['numeric_loss'].item()
            
            if 'generation_loss' in outputs:
                loss += config.STAGE2_CONFIG['generation_weight'] * outputs['generation_loss']
                total_losses['generation'] += outputs['generation_loss'].item()
        
        # Backward pass
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.STAGE2_CONFIG['gradient_clip']
        )
        
        scaler.step(optimizer)
        scaler.update()
        
        # Update metrics
        total_losses['total'] += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'diag': f"{outputs.get('diagnosis_loss', torch.tensor(0)).item():.4f}",
            'gen': f"{outputs.get('generation_loss', torch.tensor(0)).item():.4f}"
        })
        
        # Log to tensorboard
        global_step = epoch * len(dataloader) + batch_idx
        if batch_idx % config.STAGE2_CONFIG['log_interval'] == 0:
            writer.add_scalar('train/total_loss', loss.item(), global_step)
            for key in ['diagnosis', 'multilabel', 'numeric', 'generation']:
                if f'{key}_loss' in outputs:
                    writer.add_scalar(f'train/{key}_loss', outputs[f'{key}_loss'].item(), global_step)
    
    # Average losses
    avg_losses = {k: v / num_batches for k, v in total_losses.items()}
    
    return avg_losses


@torch.no_grad()
def evaluate(model, dataloader, device, epoch, writer, config, calculator):
    """Evaluate model"""
    model.eval()
    
    total_losses = {
        'total': 0, 'diagnosis': 0, 'multilabel': 0,
        'numeric': 0, 'generation': 0
    }
    
    # Collect predictions for metrics
    all_diag_preds = []
    all_diag_targets = []
    all_ml_preds = []
    all_ml_targets = []
    all_numeric_preds = []
    all_numeric_targets = []
    all_generated = []
    all_references = []
    
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        # Move to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
        
        # Forward pass
        with torch.cuda.amp.autocast(enabled=config.MIXED_PRECISION):
            outputs = model(batch, compute_all=True)
            
            # Compute loss
            loss = 0
            if 'diagnosis_loss' in outputs:
                loss += config.STAGE2_CONFIG['diagnosis_weight'] * outputs['diagnosis_loss']
                total_losses['diagnosis'] += outputs['diagnosis_loss'].item()
                all_diag_preds.append(outputs['diagnosis_logits'].cpu())
                all_diag_targets.append(batch['diagnostic_label'].cpu())
            
            if 'multilabel_loss' in outputs:
                loss += config.STAGE2_CONFIG['multilabel_weight'] * outputs['multilabel_loss']
                total_losses['multilabel'] += outputs['multilabel_loss'].item()
                all_ml_preds.append(outputs['multilabel_logits'].cpu())
                all_ml_targets.append(batch['multilabel_vector'].cpu())
            
            if 'numeric_loss' in outputs:
                loss += config.STAGE2_CONFIG['regression_weight'] * outputs['numeric_loss']
                total_losses['numeric'] += outputs['numeric_loss'].item()
                all_numeric_preds.append(outputs['numeric_predictions'].cpu())
                all_numeric_targets.append(batch['numeric_targets'].cpu())
            
            if 'generation_loss' in outputs:
                loss += config.STAGE2_CONFIG['generation_weight'] * outputs['generation_loss']
                total_losses['generation'] += outputs['generation_loss'].item()
        
        # Generate reports for evaluation
        if 'report' in batch:
            generated = model.generate_report(batch['ecg_signal'])
            all_generated.extend(generated)
            all_references.extend(batch['report'])
        
        total_losses['total'] += loss.item()
        num_batches += 1
    
    # Average losses
    avg_losses = {k: v / num_batches for k, v in total_losses.items()}
    
    # Compute metrics
    metrics = {}
    
    # Classification metrics
    if len(all_diag_preds) > 0:
        diag_preds = torch.cat(all_diag_preds, dim=0)
        diag_targets = torch.cat(all_diag_targets, dim=0)
        diag_metrics = calculator.compute_classification_metrics(
            diag_preds, diag_targets, 'multiclass'
        )
        metrics['diagnosis'] = diag_metrics
    
    # Multilabel metrics
    if len(all_ml_preds) > 0:
        ml_preds = torch.cat(all_ml_preds, dim=0)
        ml_targets = torch.cat(all_ml_targets, dim=0)
        ml_metrics = calculator.compute_classification_metrics(
            ml_preds, ml_targets, 'multilabel'
        )
        metrics['multilabel'] = ml_metrics
    
    # Regression metrics
    if len(all_numeric_preds) > 0:
        numeric_preds = torch.cat(all_numeric_preds, dim=0)
        numeric_targets = torch.cat(all_numeric_targets, dim=0)
        numeric_metrics = calculator.compute_regression_metrics(
            numeric_preds, numeric_targets
        )
        metrics['numeric'] = numeric_metrics
    
    # Generation metrics (sample first 100 for speed)
    if len(all_generated) > 0:
        sample_size = min(100, len(all_generated))
        gen_sample = all_generated[:sample_size]
        ref_sample = all_references[:sample_size]
        
        # Get multilabel predictions for medical accuracy
        if len(all_ml_preds) > 0:
            ml_preds_sample = ml_preds[:sample_size]
            ml_targets_sample = ml_targets[:sample_size]
            
            gen_metrics = calculator.compute_generation_metrics(
                gen_sample, ref_sample,
                ml_preds_sample, ml_targets_sample
            )
            metrics['generation'] = gen_metrics
    
    # Log to tensorboard
    writer.add_scalar('val/total_loss', avg_losses['total'], epoch)
    for key, value in avg_losses.items():
        if key != 'total' and value > 0:
            writer.add_scalar(f'val/{key}_loss', value, epoch)
    
    # Log metrics
    for task, task_metrics in metrics.items():
        for metric_name, metric_value in task_metrics.items():
            writer.add_scalar(f'val/{task}_{metric_name}', metric_value, epoch)
    
    return avg_losses, metrics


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
        batch_size=Config.STAGE2_CONFIG['batch_size'],
        shuffle=True
    )
    
    val_loader = get_dataloader(
        split='val',
        batch_size=Config.STAGE2_CONFIG['batch_size'],
        shuffle=False
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Build model
    print("Building model...")
    model = build_stage2_model(Config, stage1_checkpoint=args.stage1_checkpoint)
    model = model.to(Config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=Config.STAGE2_CONFIG['learning_rate'],
        weight_decay=Config.STAGE2_CONFIG['weight_decay']
    )
    
    # Learning rate scheduler
    total_steps = len(train_loader) * Config.STAGE2_CONFIG['num_epochs']
    warmup_steps = Config.STAGE2_CONFIG['warmup_steps']
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler(enabled=Config.MIXED_PRECISION)
    
    # Metrics calculator
    calculator = MetricsCalculator()
    
    # Tensorboard writer
    writer = SummaryWriter(log_dir=Config.CHECKPOINT_DIR / "stage2" / "logs")
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    
    for epoch in range(1, Config.STAGE2_CONFIG['num_epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{Config.STAGE2_CONFIG['num_epochs']}")
        print(f"{'='*50}")
        
        # Train
        train_losses = train_epoch(
            model, train_loader, optimizer, scaler,
            Config.DEVICE, epoch, writer, Config, calculator
        )
        
        print(f"Train Losses:")
        for k, v in train_losses.items():
            print(f"  {k}: {v:.4f}")
        
        # Evaluate
        val_losses, val_metrics = evaluate(
            model, val_loader, Config.DEVICE, epoch, writer, Config, calculator
        )
        
        print(f"\nVal Losses:")
        for k, v in val_losses.items():
            print(f"  {k}: {v:.4f}")
        
        print(f"\nVal Metrics:")
        for task, task_metrics in val_metrics.items():
            print(f"  {task}:")
            for metric_name, metric_value in task_metrics.items():
                print(f"    {metric_name}: {metric_value:.4f}")
        
        # Step scheduler
        scheduler.step()
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_metrics': val_metrics,
        }
        
        # Save latest
        torch.save(
            checkpoint,
            Config.CHECKPOINT_DIR / "stage2" / "latest.pt"
        )
        
        # Save best
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage2" / "best.pt"
            )
            print(f"✓ Saved best model (val_loss: {val_losses['total']:.4f})")
        
        # Save periodic checkpoint
        if epoch % 5 == 0:
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage2" / f"epoch_{epoch}.pt"
            )
    
    writer.close()
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 2: Multi-Task Learning")
    parser.add_argument('--stage1_checkpoint', type=str, default=None,
                       help='Path to Stage 1 checkpoint')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    args = parser.parse_args()
    
    main(args)
