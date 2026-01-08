"""
Configuration file for ECG Report Generation System
"""
import torch
from pathlib import Path

class Config:
    """Master configuration for all training stages"""
    
    # Paths
    BASE_DIR = Path("e:/bpe_tokenization")
    DATA_DIR = BASE_DIR / "ptbxl"
    DATASET_DIR = BASE_DIR / "dataset"
    MODELS_DIR = BASE_DIR / "models"
    PROCESSED_DIR = BASE_DIR / "processed_data"
    CHECKPOINT_DIR = BASE_DIR / "checkpoints"
    
    # Data files
    DATABASE_CSV = DATA_DIR / "ptbxl_database.csv"
    SCP_STATEMENTS_CSV = DATA_DIR / "scp_statements.csv"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ECG Signal Parameters
    SAMPLING_RATE = 500  # Hz
    SIGNAL_LENGTH = 5000  # 10 seconds at 500Hz
    NUM_LEADS = 12
    
    # Model Architecture - Shared
    ECG_EMBEDDING_DIM = 512
    TEXT_EMBEDDING_DIM = 512
    HIDDEN_DIM = 768
    NUM_HEADS = 8
    NUM_LAYERS = 6
    DROPOUT = 0.1
    
    # Text Model
    TEXT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"  # or "bert-base-uncased"
    MAX_TEXT_LENGTH = 256
    VOCAB_SIZE = 30522
    
    # Stage 1: Contrastive Learning
    STAGE1_CONFIG = {
        "batch_size": 16,  # Reduced from 64 for 6GB GPU
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "num_epochs": 50,
        "temperature": 0.07,
        "warmup_steps": 1000,
        "gradient_clip": 1.0,
        "log_interval": 100,
        "eval_interval": 500,
    }
    
    # Stage 2: Multi-Task Learning
    STAGE2_CONFIG = {
        "batch_size": 32,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "num_epochs": 30,
        "warmup_steps": 500,
        "gradient_clip": 1.0,
        "log_interval": 50,
        "eval_interval": 200,
        "freeze_ecg_encoder": False,  # Whether to freeze Stage1 encoder
        # Task weights
        "diagnosis_weight": 1.0,
        "multilabel_weight": 0.5,
        "regression_weight": 0.3,
        "generation_weight": 2.0,
        # Generation parameters
        "max_report_length": 150,
        "num_beams": 4,
        "top_k_retrieval": 5,  # For copy mechanism
    }
    
    # Stage 3: Reinforcement Learning
    STAGE3_CONFIG = {
        "batch_size": 16,
        "learning_rate": 1e-6,
        "num_epochs": 10,
        "ppo_epochs": 4,
        "clip_epsilon": 0.2,
        "value_loss_coef": 0.5,
        "entropy_coef": 0.01,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "temperature": 1.0,  # Sampling temperature for generation
        # Reward weights
        "alpha_bleu": 0.3,
        "beta_medical": 0.5,
        "gamma_clinical": 0.2,
        "log_interval": 20,
    }
    
    # Task Specifications
    # Primary diagnostic classes (superclass)
    DIAGNOSTIC_CLASSES = [
        "NORM", "MI", "STTC", "CD", "HYP"
    ]
    NUM_DIAGNOSTIC_CLASSES = 5
    
    # Multi-label SCP codes (subclass + rhythm)
    NUM_SCP_CODES = 71  # All available SCP codes
    
    # Numeric regression targets
    REGRESSION_TARGETS = [
        "heart_rate", "p_duration", "qrs_duration", 
        "t_duration", "pr_interval", "qt_interval", "qrs_axis"
    ]
    NUM_REGRESSION_TARGETS = 7
    
    # Training parameters
    SEED = 42
    NUM_WORKERS = 0  # Set to 0 to avoid multiprocessing memory issues
    PIN_MEMORY = True
    MIXED_PRECISION = True  # Use AMP for faster training
    
    @classmethod
    def create_dirs(cls):
        """Create necessary directories"""
        cls.MODELS_DIR.mkdir(exist_ok=True)
        cls.PROCESSED_DIR.mkdir(exist_ok=True)
        cls.CHECKPOINT_DIR.mkdir(exist_ok=True)
        (cls.CHECKPOINT_DIR / "stage1").mkdir(exist_ok=True)
        (cls.CHECKPOINT_DIR / "stage2").mkdir(exist_ok=True)
        (cls.CHECKPOINT_DIR / "stage3").mkdir(exist_ok=True)
