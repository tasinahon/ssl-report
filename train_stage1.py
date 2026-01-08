"""
Training Script for Stage 1: Contrastive Pre-training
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
from stage1_contrastive import build_stage1_model
from metrics import MetricsCalculator

def train_epoch(model, dataloader, optimizer, scaler, device, epoch, writer, config):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        batch['ecg_signal'] = batch['ecg_signal'].to(device)
        
        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(enabled=config.MIXED_PRECISION):
            loss, metrics = model(batch)
        
        # Backward pass
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.STAGE1_CONFIG['gradient_clip']
        )
        
        scaler.step(optimizer)
        scaler.update()
        
        # Update metrics
        total_loss += metrics['loss']
        total_acc += metrics['accuracy']
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{metrics['loss']:.4f}",
            'acc': f"{metrics['accuracy']:.4f}"
        })
        
        # Log to tensorboard
        global_step = epoch * len(dataloader) + batch_idx
        if batch_idx % config.STAGE1_CONFIG['log_interval'] == 0:
            writer.add_scalar('train/loss', metrics['loss'], global_step)
            writer.add_scalar('train/accuracy', metrics['accuracy'], global_step)
            writer.add_scalar('train/loss_ecg_to_text', metrics['loss_ecg_to_text'], global_step)
            writer.add_scalar('train/loss_text_to_ecg', metrics['loss_text_to_ecg'], global_step)
    
    avg_loss = total_loss / num_batches
    avg_acc = total_acc / num_batches
    
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(model, dataloader, device, epoch, writer, config):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        # Move to device
        batch['ecg_signal'] = batch['ecg_signal'].to(device)
        
        # Forward pass
        with torch.cuda.amp.autocast(enabled=config.MIXED_PRECISION):
            loss, metrics = model(batch)
        
        total_loss += metrics['loss']
        total_acc += metrics['accuracy']
        num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_acc = total_acc / num_batches
    
    # Log to tensorboard
    writer.add_scalar('val/loss', avg_loss, epoch)
    writer.add_scalar('val/accuracy', avg_acc, epoch)
    
    return avg_loss, avg_acc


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
        batch_size=Config.STAGE1_CONFIG['batch_size'],
        shuffle=True,
        return_reports=True,
        return_labels=False,
        return_numeric=False
    )
    
    val_loader = get_dataloader(
        split='val',
        batch_size=Config.STAGE1_CONFIG['batch_size'],
        shuffle=False,
        return_reports=True,
        return_labels=False,
        return_numeric=False
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Build model
    print("Building model...")
    model = build_stage1_model(Config)
    model = model.to(Config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=Config.STAGE1_CONFIG['learning_rate'],
        weight_decay=Config.STAGE1_CONFIG['weight_decay']
    )
    
    # Learning rate scheduler
    total_steps = len(train_loader) * Config.STAGE1_CONFIG['num_epochs']
    warmup_steps = Config.STAGE1_CONFIG['warmup_steps']
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler(enabled=Config.MIXED_PRECISION)
    
    # Tensorboard writer
    writer = SummaryWriter(log_dir=Config.CHECKPOINT_DIR / "stage1" / "logs")
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    
    for epoch in range(1, Config.STAGE1_CONFIG['num_epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{Config.STAGE1_CONFIG['num_epochs']}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scaler,
            Config.DEVICE, epoch, writer, Config
        )
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        # Evaluate
        val_loss, val_acc = evaluate(
            model, val_loader, Config.DEVICE, epoch, writer, Config
        )
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Step scheduler
        scheduler.step()
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
        }
        
        # Save latest
        torch.save(
            checkpoint,
            Config.CHECKPOINT_DIR / "stage1" / "latest.pt"
        )
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage1" / "best.pt"
            )
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        
        # Save periodic checkpoint
        if epoch % 10 == 0:
            torch.save(
                checkpoint,
                Config.CHECKPOINT_DIR / "stage1" / f"epoch_{epoch}.pt"
            )
    
    writer.close()
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 1: Contrastive Learning")
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    main(args)
