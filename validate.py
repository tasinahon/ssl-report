"""
Validation and Testing Script
Run this to verify all components work correctly before training
"""
import torch
import sys
from pathlib import Path

def test_imports():
    """Test all imports"""
    print("=" * 60)
    print("1. Testing Imports...")
    print("=" * 60)
    
    try:
        from config import Config
        print("✓ config.py")
        
        from data_loader import PTBXLDataset, get_dataloader
        print("✓ data_loader.py")
        
        from ecg_encoder import ECGEncoder
        print("✓ ecg_encoder.py")
        
        from text_encoder import TextEncoder
        print("✓ text_encoder.py")
        
        from stage1_contrastive import build_stage1_model
        print("✓ stage1_contrastive.py")
        
        from stage2_multitask import build_stage2_model
        print("✓ stage2_multitask.py")
        
        from stage3_reinforcement import build_stage3_model
        print("✓ stage3_reinforcement.py")
        
        from metrics import MetricsCalculator
        print("✓ metrics.py")
        
        print("\n✓ All imports successful!\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Import failed: {e}\n")
        return False

def test_config():
    """Test configuration"""
    print("=" * 60)
    print("2. Testing Configuration...")
    print("=" * 60)
    
    try:
        from config import Config
        
        print(f"Device: {Config.DEVICE}")
        print(f"ECG Embedding Dim: {Config.ECG_EMBEDDING_DIM}")
        print(f"Text Embedding Dim: {Config.TEXT_EMBEDDING_DIM}")
        print(f"Num Diagnostic Classes: {Config.NUM_DIAGNOSTIC_CLASSES}")
        print(f"Num SCP Codes: {Config.NUM_SCP_CODES}")
        
        # Create directories
        Config.create_dirs()
        print("\n✓ Configuration validated!\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Configuration failed: {e}\n")
        return False

def test_data_loading():
    """Test data loading"""
    print("=" * 60)
    print("3. Testing Data Loading...")
    print("=" * 60)
    
    try:
        from config import Config
        from data_loader import get_dataloader
        
        # Check if dataset exists
        if not Config.DATABASE_CSV.exists():
            print(f"✗ Dataset not found at {Config.DATABASE_CSV}")
            print("  Please download PTB-XL dataset first.")
            return False
        
        print("Creating dataloader...")
        loader = get_dataloader('train', batch_size=2)
        
        print("Loading one batch...")
        batch = next(iter(loader))
        
        print("\nBatch contents:")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"  {key}: type={type(value)}, len={len(value)}")
        
        print("\nSample report:")
        if 'report' in batch and batch['report'] and batch['report'][0]:
            report_text = batch['report'][0]
            preview = report_text[:100] if len(report_text) > 100 else report_text
            print(f"  {preview}..." if len(report_text) > 100 else f"  {preview}")
        else:
            print("  (no report text available)")
        
        print("\n✓ Data loading successful!\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Data loading failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False

def test_models():
    """Test model building"""
    print("=" * 60)
    print("4. Testing Model Building...")
    print("=" * 60)
    
    try:
        from config import Config
        from ecg_encoder import ECGEncoder
        from text_encoder import TextEncoder
        from stage1_contrastive import build_stage1_model
        
        print("\nBuilding ECG Encoder...")
        ecg_encoder = ECGEncoder(
            num_leads=12,
            embedding_dim=512,
            hidden_dim=512,
            num_heads=8,
            num_layers=4
        )
        print(f"  Parameters: {sum(p.numel() for p in ecg_encoder.parameters()):,}")
        
        # Test forward pass
        x = torch.randn(2, 12, 5000)
        out = ecg_encoder(x)
        print(f"  Output shape: {out.shape}")
        print("  ✓ ECG Encoder works")
        
        print("\nBuilding Text Encoder (Stage 1)...)")
        text_encoder = TextEncoder(
            model_name=Config.TEXT_MODEL_NAME,
            embedding_dim=Config.TEXT_EMBEDDING_DIM
        )
        print(f"  Parameters: {sum(p.numel() for p in text_encoder.parameters()):,}")
        print("  ✓ Text Encoder works")
        
        print("\nBuilding Stage 1 Model...")
        model = build_stage1_model(Config)
        model = model.to(Config.DEVICE)
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print("  ✓ Stage 1 Model works")
        
        print("\n✓ All models built successfully!\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Model building failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False

def test_forward_pass():
    """Test forward pass through all model stages"""
    print("=" * 60)
    print("5. Testing Forward Pass...")
    print("=" * 60)
    
    # === Stage 1: Contrastive Learning ===
    try:
        from config import Config
        from stage1_contrastive import build_stage1_model
        
        print("\nTesting Stage 1 forward pass...")
        model = build_stage1_model(Config)
        model = model.to(Config.DEVICE)
        model.eval()
        
        batch = {
            'ecg_signal': torch.randn(2, 12, 5000).to(Config.DEVICE),
            'report': [
                "Normal sinus rhythm, no abnormalities detected.",
                "ST elevation in leads II, III, aVF suggesting inferior STEMI."
            ]
        }
        
        with torch.no_grad():
            loss, metrics = model(batch)
        
        print(f"  Stage 1 Loss: {loss.item():.4f}")
        print(f"  Stage 1 Accuracy: {metrics['accuracy']:.4f}")
        print("  ✓ Stage 1 forward works")
        
    except Exception as e:
        print(f"  ✗ Stage 1 forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # === Stage 2: Multi-task Learning ===
    try:
        from stage2_multitask import build_stage2_model
        
        print("\nTesting Stage 2 forward pass...")
        model = build_stage2_model(Config)
        model = model.to(Config.DEVICE)
        model.eval()
        
        batch = {
            'ecg_signal': torch.randn(2, 12, 5000).to(Config.DEVICE),
            'diagnostic_label': torch.randint(0, 5, (2,)).to(Config.DEVICE),
            'multilabel_vector': torch.rand(2, 71).to(Config.DEVICE),
            'numeric_targets': torch.randn(2, 7).to(Config.DEVICE),
            'report': [
                "Normal sinus rhythm.",
                "ST elevation detected."
            ],
        }
        
        with torch.no_grad():
            outputs = model(batch, compute_all=True)
        
        print(f"  Output keys: {list(outputs.keys())}")
        print("  ✓ Stage 2 forward works")
        
        # Test report generation
        print("\nTesting Stage 2 report generation...")
        with torch.no_grad():
            generated = model.generate_report(batch['ecg_signal'], num_beams=4)
        print(f"  Generated: {generated[0][:80]}...")
        print("  ✓ Stage 2 generation works")
        
    except Exception as e:
        print(f"  ✗ Stage 2 forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # === Stage 3: Reinforcement Learning (Build Only) ===
    try:
        from stage3_reinforcement import RLModel, PPOTrainer
        
        print("\nTesting Stage 3 model build...")
        stage2_model = build_stage2_model(Config)
        rl_model = RLModel(stage2_model)
        rl_model = rl_model.to(Config.DEVICE)
        
        print(f"  RL Model Parameters: {sum(p.numel() for p in rl_model.parameters()):,}")
        print("  ✓ Stage 3 build works")
        
        # Test PPO trainer initialization
        print("\nTesting PPO Trainer initialization...")
        ppo_trainer = PPOTrainer(
            model=stage2_model,
            value_network=rl_model.value_network,
            config=Config.STAGE3_CONFIG
        )
        print("  ✓ PPO Trainer initialization works")
        
    except Exception as e:
        print(f"  ✗ Stage 3 build failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n✓ All forward passes successful!\n")
    return True

def test_metrics():
    """Test metrics calculation"""
    print("=" * 60)
    print("6. Testing Metrics...")
    print("=" * 60)
    
    try:
        from metrics import MetricsCalculator
        
        calculator = MetricsCalculator()
        
        # Test classification
        print("Testing classification metrics...")
        preds = torch.randn(10, 5)
        targets = torch.randint(0, 5, (10,))
        metrics = calculator.compute_classification_metrics(preds, targets, 'multiclass')
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        
        # Test generation
        print("Testing generation metrics...")
        generated = ["Normal sinus rhythm with no abnormalities."]
        references = ["Normal ECG with regular sinus rhythm."]
        bleu = calculator.compute_bleu(generated, references)
        print(f"  BLEU: {bleu:.4f}")
        
        print("\n✓ Metrics calculation successful!\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Metrics calculation failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("ECG REPORT GENERATION - VALIDATION SCRIPT")
    print("=" * 60 + "\n")
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Configuration", test_config()))
    results.append(("Data Loading", test_data_loading()))
    results.append(("Model Building", test_models()))
    results.append(("Forward Pass", test_forward_pass()))
    results.append(("Metrics", test_metrics()))
    
    # Summary
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} - {name}")
    
    total_passed = sum(1 for _, passed in results if passed)
    total_tests = len(results)
    
    print(f"\nTotal: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All validation checks passed! Ready to train.")
        print("\nNext steps:")
        print("  1. Train Stage 1: python train_stage1.py")
        print("  2. Train Stage 2: python train_stage2.py --stage1_checkpoint checkpoints/stage1/best.pt")
        print("  3. Train Stage 3: python train_stage3.py --stage2_checkpoint checkpoints/stage2/best.pt")
    else:
        print("\n⚠️  Some validation checks failed. Please fix errors before training.")
        return 1
    
    print("=" * 60 + "\n")
    return 0

if __name__ == "__main__":
    sys.exit(main())
