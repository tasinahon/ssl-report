# ECG Report Generation: Multi-Stage Training Architecture

A complete implementation of a 3-stage deep learning pipeline for automated ECG report generation, combining contrastive learning, multi-task learning, and reinforcement learning.

## Architecture Overview

### Stage 1: ECG-Text Contrastive Pre-training (CLIP-style)
- **ECG Encoder**: ResNet + Transformer → 512-d embedding
- **Text Encoder**: Clinical BERT → 512-d embedding
- **Objective**: Align ECG signals with their text reports using contrastive loss
- **Output**: Pre-trained ECG and text encoders with semantic alignment

### Stage 2: Multi-Task Co-Training
Uses the pre-trained ECG encoder with 4 simultaneous tasks:
1. **Diagnosis Classification**: 5-class primary diagnosis (NORM, MI, STTC, CD, HYP)
2. **Multi-label SCP Prediction**: 71 SCP codes with likelihoods
3. **Numeric Regression**: Heart rate, intervals, axis (7 measurements)
4. **Report Generation**: GPT-2 based with cross-attention to ECG features

### Stage 3: Reinforcement Learning Fine-tuning
- **Algorithm**: Proximal Policy Optimization (PPO)
- **Reward Function**: 
  - α * BLEU (text similarity)
  - β * Medical Accuracy (SCP code prediction)
  - γ * Clinical Relevance (medical term overlap)
- **Objective**: Optimize report generation for medical accuracy and relevance

## Project Structure

```
bpe_tokenization/
├── config.py                    # Configuration and hyperparameters
├── data_loader.py              # PTB-XL dataset loading
├── ecg_encoder.py              # ECG signal encoder (ResNet + Transformer)
├── text_encoder.py             # Text encoder (Clinical BERT)
├── stage1_contrastive.py       # Stage 1: Contrastive learning
├── stage2_multitask.py         # Stage 2: Multi-task model
├── stage3_reinforcement.py     # Stage 3: RL with PPO
├── metrics.py                  # Evaluation metrics
├── train_stage1.py             # Training script for Stage 1
├── train_stage2.py             # Training script for Stage 2
├── train_stage3.py             # Training script for Stage 3
├── requirements.txt            # Python dependencies
├── ptbxl/                      # PTB-XL dataset
│   ├── ptbxl_database.csv
│   ├── scp_statements.csv
│   └── records500/
├── checkpoints/                # Model checkpoints (created automatically)
│   ├── stage1/
│   ├── stage2/
│   └── stage3/
└── models/                     # Saved models
```

## Installation

### 1. Clone and Setup Environment

```bash
cd e:/bpe_tokenization
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download PTB-XL Dataset

The dataset should be in `ptbxl/` directory with the following structure:
- `ptbxl_database.csv` - Main database
- `scp_statements.csv` - SCP code descriptions
- `records500/` - ECG recordings at 500 Hz

## Training Pipeline

### Stage 1: Contrastive Pre-training

Train ECG and text encoders to align in a shared embedding space:

```bash
python train_stage1.py
```

**Key Parameters** (in `config.py`):
- Batch size: 64
- Learning rate: 1e-4
- Epochs: 50
- Temperature: 0.07

**Expected Output**:
- Checkpoint: `checkpoints/stage1/best.pt`
- Metrics: Contrastive accuracy ~70-85%
- Training time: ~10-15 hours on single GPU

### Stage 2: Multi-Task Learning

Train multi-task model using pre-trained ECG encoder:

```bash
python train_stage2.py --stage1_checkpoint checkpoints/stage1/best.pt
```

**Key Parameters**:
- Batch size: 32
- Learning rate: 5e-5
- Epochs: 30
- Task weights: diagnosis(1.0), multilabel(0.5), regression(0.3), generation(2.0)

**Expected Output**:
- Checkpoint: `checkpoints/stage2/best.pt`
- Metrics:
  - Diagnosis accuracy: ~85-90%
  - Multilabel F1: ~60-70%
  - BLEU score: ~0.30-0.45
  - ROUGE-L: ~0.40-0.55

**Training time**: ~20-30 hours on single GPU

### Stage 3: Reinforcement Learning

Fine-tune report generation with medical metrics:

```bash
python train_stage3.py --stage2_checkpoint checkpoints/stage2/best.pt
```

**Key Parameters**:
- Batch size: 16
- Learning rate: 1e-6
- Epochs: 10
- Reward weights: BLEU(0.3), Medical(0.5), Clinical(0.2)

**Expected Output**:
- Checkpoint: `checkpoints/stage3/best.pt`
- Metrics:
  - Improved BLEU: +5-10% over Stage 2
  - Higher medical accuracy
  - Better clinical relevance

**Training time**: ~5-10 hours on single GPU

## Model Evaluation

### Inference Example

```python
import torch
from config import Config
from stage2_multitask import build_stage2_model

# Load trained model
model = build_stage2_model(Config)
checkpoint = torch.load('checkpoints/stage2/best.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(Config.DEVICE)
model.eval()

# Generate report
with torch.no_grad():
    ecg_signal = torch.randn(1, 12, 5000).to(Config.DEVICE)  # Load actual ECG
    reports = model.generate_report(ecg_signal, num_beams=4)
    print(reports[0])
```

### Metrics Calculation

```python
from metrics import MetricsCalculator

calculator = MetricsCalculator()

# Generation metrics
gen_metrics = calculator.compute_generation_metrics(
    generated=generated_reports,
    references=reference_reports,
    predicted_scp=predicted_scp_codes,
    true_scp=true_scp_codes
)

print(f"BLEU: {gen_metrics['bleu']:.4f}")
print(f"ROUGE-L: {gen_metrics['rougeL']:.4f}")
print(f"Medical Accuracy: {gen_metrics['medical_accuracy']:.4f}")
print(f"Clinical Relevance: {gen_metrics['clinical_relevance']:.4f}")
```

## Configuration

All hyperparameters are centralized in `config.py`:

### Key Configurations:

**Model Architecture**:
- ECG embedding dimension: 512
- Text embedding dimension: 512
- Hidden dimension: 768
- Transformer heads: 8
- Transformer layers: 6

**Data**:
- Signal length: 5000 samples (10 seconds at 500 Hz)
- Number of leads: 12
- Max report length: 150 tokens

**Training**:
- Mixed precision: Enabled (AMP)
- Gradient clipping: 1.0
- Warmup steps: Stage1(1000), Stage2(500)

## Model Checkpoints

Checkpoints are saved in `checkpoints/` directory:

**Directory Structure**:
```
checkpoints/
├── stage1/
│   ├── best.pt          # Best validation loss
│   ├── latest.pt        # Most recent epoch
│   └── epoch_X.pt       # Periodic checkpoints
├── stage2/
│   ├── best.pt
│   ├── latest.pt
│   └── epoch_X.pt
└── stage3/
    ├── best.pt
    ├── latest.pt
    └── epoch_X.pt
```

**Checkpoint Contents**:
- `model_state_dict`: Model weights
- `optimizer_state_dict`: Optimizer state
- `scheduler_state_dict`: LR scheduler state
- `epoch`: Training epoch
- Training/validation metrics

## Key Features

### 1. Efficient Training
- **Mixed Precision**: 2x faster training, 50% memory reduction
- **Gradient Accumulation**: Support for larger effective batch sizes
- **DataLoader Optimization**: Multi-worker data loading with pinned memory

### 2. Comprehensive Metrics
- **Classification**: Accuracy, F1 (macro/micro), Precision, Recall, AUC
- **Regression**: MSE, MAE, RMSE
- **Generation**: BLEU-4, ROUGE (1/2/L), Medical Accuracy, Clinical Relevance

### 3. Robust Architecture
- **Residual Connections**: Better gradient flow
- **Layer Normalization**: Stable training
- **Cross-Attention**: Effective ECG-text fusion
- **Pre-trained Encoders**: Faster convergence

### 4. Medical Domain Adaptation
- **Clinical BERT**: Medical language understanding
- **SCP Codes**: Standardized cardiac diagnoses
- **Medical Term Extraction**: Domain-specific evaluation
- **RL Rewards**: Optimized for medical accuracy

## Performance Benchmarks

### Expected Performance on PTB-XL:

**Stage 1 (Contrastive)**:
- Contrastive Accuracy: 75-85%
- ECG→Text Retrieval (Top-5): 85-92%

**Stage 2 (Multi-Task)**:
- Diagnosis Accuracy: 85-90%
- Multilabel F1-Macro: 60-70%
- Regression RMSE: <15% relative error
- BLEU-4: 0.30-0.45
- ROUGE-L: 0.40-0.55

**Stage 3 (RL Fine-tuned)**:
- BLEU-4: 0.35-0.50 (+10-15%)
- Medical Accuracy: 75-85%
- Clinical Relevance: 0.65-0.80

### Hardware Requirements:
- **GPU**: 16GB+ VRAM (RTX 3090 / A5000 / V100)
- **RAM**: 32GB+
- **Storage**: 50GB+ for dataset + checkpoints
- **Training Time**: ~35-55 hours total (all 3 stages)

## Debugging and Validation

### Test Individual Components:

```bash
# Test data loading
python data_loader.py

# Test ECG encoder
python ecg_encoder.py

# Test text encoder
python text_encoder.py

# Test Stage 1 model
python stage1_contrastive.py

# Test Stage 2 model
python stage2_multitask.py

# Test Stage 3 model
python stage3_reinforcement.py

# Test metrics
python metrics.py
```

### Monitor Training:

```bash
# Launch tensorboard
tensorboard --logdir checkpoints/
```

### Common Issues:

1. **CUDA Out of Memory**:
   - Reduce batch size in `config.py`
   - Enable gradient checkpointing
   - Use smaller model dimensions

2. **Slow Data Loading**:
   - Increase `NUM_WORKERS` in config
   - Preprocess and cache ECG signals
   - Use SSD for dataset storage

3. **Poor Generation Quality**:
   - Increase Stage 1 training epochs
   - Adjust task weights in Stage 2
   - Tune RL reward weights in Stage 3

## Citation

If you use this code, please cite:

```bibtex
@software{ecg_report_generation,
  title={ECG Report Generation: Multi-Stage Training Architecture},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/ecg-report-generation}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- PTB-XL Dataset: Physikalisch-Technische Bundesanstalt
- Clinical BERT: Emily Alsentzer et al.
- Transformers Library: Hugging Face
- CLIP: OpenAI

---

**Note**: This is a research implementation. For clinical use, please ensure proper validation and regulatory approval.
