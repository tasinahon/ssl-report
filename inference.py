"""
Inference Script - Generate Reports from Trained Models
"""
import torch
import argparse
from pathlib import Path
import numpy as np

from config import Config
from stage2_multitask import build_stage2_model
from stage3_reinforcement import build_stage3_model
from data_loader import get_dataloader
from metrics import MetricsCalculator

def load_model(checkpoint_path: str, stage: int = 2):
    """Load trained model from checkpoint"""
    print(f"Loading model from {checkpoint_path}...")
    
    if stage == 2:
        model = build_stage2_model(Config)
        checkpoint = torch.load(checkpoint_path, map_location=Config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(Config.DEVICE)
        model.eval()
        
        print(f"✓ Model loaded successfully")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        
        return model
        
    elif stage == 3:
        from stage3_reinforcement import RLModel
        
        # Load Stage-3 checkpoint (contains full RLModel state dict)
        stage3_ckpt = torch.load(checkpoint_path, map_location=Config.DEVICE)
        
        # Get stage2 checkpoint path (fallback to path replacement)
        stage2_path = stage3_ckpt.get('stage2_checkpoint', None)
        if stage2_path is None:
            stage2_path = checkpoint_path.replace('stage3', 'stage2').replace('RL', 'multitask')
            print(f"Warning: Using inferred Stage-2 path: {stage2_path}")
        
        # Build Stage-2 base model
        stage2_model = build_stage2_model(Config)
        
        # Build full RL model
        rl_model = RLModel(stage2_model)
        
        # Load Stage-3 checkpoint (contains both multitask + value network)
        rl_model.load_state_dict(stage3_ckpt['model_state_dict'])
        rl_model = rl_model.to(Config.DEVICE)
        rl_model.eval()
        
        print(f"✓ Loaded Stage-3 RL model")
        print(f"  Epoch: {stage3_ckpt.get('epoch', 'N/A')}")
        print(f"  Extracting multitask model for inference")
        
        # Return only multitask model for inference (value network not needed)
        return rl_model.multitask_model
        
    else:
        raise ValueError(f"Stage {stage} not supported for inference")

def generate_reports(model, dataloader, num_samples: int = 10, num_beams: int = 4):
    """Generate reports for samples from dataloader"""
    
    calculator = MetricsCalculator()
    results = []
    
    print(f"\nGenerating reports for {num_samples} samples...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx * batch['ecg_signal'].shape[0] >= num_samples:
                break
            
            # Move to device
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(Config.DEVICE)
            
            # Get predictions (compute_all=True to get all task outputs)
            outputs = model(batch, compute_all=True)
            
            # Generate reports
            generated = model.generate_report(batch['ecg_signal'], num_beams=num_beams)
            
            # Get diagnosis predictions
            if 'diagnosis_logits' in outputs:
                diag_preds = torch.argmax(outputs['diagnosis_logits'], dim=1).cpu().numpy()
                diag_names = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
                
            # Process each sample in batch
            batch_size = batch['ecg_signal'].shape[0]
            for i in range(batch_size):
                sample_idx = batch_idx * dataloader.batch_size + i
                if sample_idx >= num_samples:
                    break
                
                # Handle ecg_id safely (may not exist in all datasets)
                if 'ecg_id' in batch and batch['ecg_id'] is not None:
                    sample_id = int(batch['ecg_id'][i].item())
                else:
                    sample_id = sample_idx
                
                result = {
                    'sample_id': sample_id,
                    'generated_report': generated[i],
                    'reference_report': batch['report'][i] if 'report' in batch else None,
                }
                
                # Add diagnosis
                if 'diagnosis_logits' in outputs:
                    result['predicted_diagnosis'] = diag_names[diag_preds[i]]
                    result['true_diagnosis'] = diag_names[batch['diagnostic_label'][i].item()]
                
                results.append(result)
    
    return results

def evaluate_model(model, dataloader):
    """Comprehensive evaluation of model"""
    
    calculator = MetricsCalculator()
    
    print("\nEvaluating model on validation set...")
    
    all_generated = []
    all_references = []
    all_diag_preds = []
    all_diag_targets = []
    all_ml_preds = []
    all_ml_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move to device
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(Config.DEVICE)
            
            # Get predictions (compute_all=True to get all task outputs)
            outputs = model(batch, compute_all=True)
            
            # Collect predictions
            if 'diagnosis_logits' in outputs:
                all_diag_preds.append(outputs['diagnosis_logits'].cpu())
                all_diag_targets.append(batch['diagnostic_label'].cpu())
            
            if 'multilabel_logits' in outputs:
                all_ml_preds.append(torch.sigmoid(outputs['multilabel_logits']).cpu())
                all_ml_targets.append(batch['multilabel_vector'].cpu())
            
            # Generate reports
            if 'report' in batch:
                generated = model.generate_report(batch['ecg_signal'])
                all_generated.extend(generated)
                all_references.extend(batch['report'])
    
    # Compute metrics
    metrics = {}
    
    # Classification metrics
    if len(all_diag_preds) > 0:
        diag_preds = torch.cat(all_diag_preds, dim=0)
        diag_targets = torch.cat(all_diag_targets, dim=0)
        metrics['diagnosis'] = calculator.compute_classification_metrics(
            diag_preds, diag_targets, 'multiclass'
        )
    
    # Multilabel metrics
    if len(all_ml_preds) > 0:
        ml_preds = torch.cat(all_ml_preds, dim=0)
        ml_targets = torch.cat(all_ml_targets, dim=0)
        metrics['multilabel'] = calculator.compute_classification_metrics(
            ml_preds, ml_targets, 'multilabel'
        )
    
    # Generation metrics
    if len(all_generated) > 0:
        # Use first 100 samples for detailed metrics
        sample_size = min(100, len(all_generated))
        
        if len(all_ml_preds) > 0:
            metrics['generation'] = calculator.compute_generation_metrics(
                all_generated[:sample_size],
                all_references[:sample_size],
                ml_preds[:sample_size],
                ml_targets[:sample_size]
            )
    
    return metrics

def print_results(results):
    """Pretty print generation results"""
    
    print("\n" + "=" * 80)
    print("GENERATED REPORTS")
    print("=" * 80)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Sample ID: {result['sample_id']}")
        print("-" * 80)
        
        if 'predicted_diagnosis' in result:
            print(f"Diagnosis: {result['predicted_diagnosis']} (True: {result['true_diagnosis']})")
            print()
        
        print("Generated Report:")
        print(f"  {result['generated_report']}")
        
        if result['reference_report']:
            print("\nReference Report:")
            print(f"  {result['reference_report']}")
        
        print("-" * 80)

def print_metrics(metrics):
    """Pretty print evaluation metrics"""
    
    print("\n" + "=" * 80)
    print("EVALUATION METRICS")
    print("=" * 80)
    
    for task, task_metrics in metrics.items():
        print(f"\n{task.upper()}:")
        for metric_name, metric_value in task_metrics.items():
            print(f"  {metric_name:20s}: {metric_value:.4f}")

def main(args):
    # Set device
    Config.DEVICE = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {Config.DEVICE}")
    
    # Load model
    model = load_model(args.checkpoint, stage=args.stage)
    
    # Create dataloader
    print(f"\nLoading {args.split} dataset...")
    dataloader = get_dataloader(
        split=args.split,
        batch_size=args.batch_size,
        shuffle=False
    )
    
    if args.mode == 'generate':
        # Generate reports for samples
        results = generate_reports(
            model, dataloader,
            num_samples=args.num_samples,
            num_beams=args.num_beams
        )
        
        # Print results
        print_results(results)
        
        # Save to file if requested
        if args.output:
            import json
            output_path = Path(args.output)
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Results saved to {output_path}")
    
    elif args.mode == 'evaluate':
        # Full evaluation
        metrics = evaluate_model(model, dataloader)
        
        # Print metrics
        print_metrics(metrics)
        
        # Save metrics if requested
        if args.output:
            import json
            output_path = Path(args.output)
            with open(output_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"\n✓ Metrics saved to {output_path}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ECG Reports")
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--stage', type=int, default=2, choices=[2, 3],
                       help='Model stage (2 or 3)')
    parser.add_argument('--mode', type=str, default='generate',
                       choices=['generate', 'evaluate'],
                       help='Mode: generate samples or full evaluation')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to use')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for inference')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to generate (for generate mode)')
    parser.add_argument('--num_beams', type=int, default=4,
                       help='Number of beams for beam search')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path (JSON)')
    parser.add_argument('--cpu', action='store_true',
                       help='Use CPU instead of GPU')
    
    args = parser.parse_args()
    
    main(args)
