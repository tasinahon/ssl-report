"""
Quick Test Script - Verify Everything Works
Run this before starting full training
"""

def quick_test():
    print("\n" + "="*70)
    print("ECG REPORT GENERATION - QUICK TEST")
    print("="*70 + "\n")
    
    # Test 1: Imports
    print("1. Testing imports...")
    try:
        from config import Config
        from ecg_encoder import ECGEncoder
        from text_encoder import TextEncoder
        from stage1_contrastive import build_stage1_model
        print("   ✓ All imports successful")
    except Exception as e:
        print(f"   ✗ Import failed: {e}")
        return False
    
    # Test 2: Device
    print("\n2. Checking device...")
    import torch
    print(f"   Device: {Config.DEVICE}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
    else:
        print("   ⚠️  No GPU detected - training will be slow")
    
    # Test 3: Dataset
    print("\n3. Checking dataset...")
    if Config.DATABASE_CSV.exists():
        print(f"   ✓ Dataset found at {Config.DATABASE_CSV}")
        import pandas as pd
        df = pd.read_csv(Config.DATABASE_CSV)
        print(f"   Total samples: {len(df):,}")
    else:
        print(f"   ✗ Dataset not found at {Config.DATABASE_CSV}")
        print("   Please download PTB-XL dataset")
        return False
    
    # Test 4: Model creation
    print("\n4. Testing model creation...")
    try:
        model = build_stage1_model(Config)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   ✓ Model created")
        print(f"   Parameters: {total_params:,}")
    except Exception as e:
        print(f"   ✗ Model creation failed: {e}")
        return False
    
    # Test 5: Forward pass
    print("\n5. Testing forward pass...")
    try:
        import torch
        batch = {
            'ecg_signal': torch.randn(2, 12, 5000).to(Config.DEVICE),
            'report': ["Test report 1", "Test report 2"]
        }
        model = model.to(Config.DEVICE)
        model.eval()
        with torch.no_grad():
            loss, metrics = model(batch)
        print(f"   ✓ Forward pass successful")
        print(f"   Loss: {loss.item():.4f}")
    except Exception as e:
        print(f"   ✗ Forward pass failed: {e}")
        return False
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED - READY TO TRAIN!")
    print("="*70)
    
    print("\nQuick Start Commands:")
    print("  Stage 1: python train_stage1.py")
    print("  Stage 2: python train_stage2.py --stage1_checkpoint checkpoints/stage1/best.pt")
    print("  Stage 3: python train_stage3.py --stage2_checkpoint checkpoints/stage2/best.pt")
    
    print("\nFor full validation: python validate.py")
    print("\n" + "="*70 + "\n")
    
    return True

if __name__ == "__main__":
    import sys
    success = quick_test()
    sys.exit(0 if success else 1)
