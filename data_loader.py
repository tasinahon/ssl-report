"""
PTB-XL Data Loading and Preprocessing
"""
import torch
import numpy as np
import pandas as pd
import wfdb
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import ast
from typing import Dict, List, Tuple, Optional
from config import Config

class PTBXLDataset(Dataset):
    """PTB-XL Dataset with ECG signals and reports"""
    
    def __init__(self, 
                 split: str = 'train',
                 sampling_rate: int = 500,
                 return_reports: bool = True,
                 return_labels: bool = True,
                 return_numeric: bool = True):
        """
        Args:
            split: 'train', 'val', or 'test'
            sampling_rate: Target sampling rate (100 or 500 Hz)
            return_reports: Whether to return text reports
            return_labels: Whether to return classification labels
            return_numeric: Whether to return numeric measurements
        """
        super().__init__()
        self.split = split
        self.sampling_rate = sampling_rate
        self.return_reports = return_reports
        self.return_labels = return_labels
        self.return_numeric = return_numeric
        
        # Load database
        print(f"Loading PTB-XL database for {split} split...")
        self.data_dir = Config.DATA_DIR
        self.df = pd.read_csv(Config.DATABASE_CSV, index_col='ecg_id')
        self.scp_df = pd.read_csv(Config.SCP_STATEMENTS_CSV, index_col=0)
        
        # Filter by split
        self.df = self.df[self.df.strat_fold <= (8 if split == 'train' else (9 if split == 'val' else 10))]
        if split == 'train':
            self.df = self.df[self.df.strat_fold <= 8]
        elif split == 'val':
            self.df = self.df[self.df.strat_fold == 9]
        else:  # test
            self.df = self.df[self.df.strat_fold == 10]
        
        # Parse SCP codes
        self.df['scp_codes_dict'] = self.df.scp_codes.apply(lambda x: ast.literal_eval(x))
        
        # Build label mappings
        self._build_label_mappings()
        
        print(f"Loaded {len(self.df)} samples for {split}")
        
    def _build_label_mappings(self):
        """Build mappings for classification tasks"""
        # Superclass (diagnostic) mapping
        self.superclass_map = {
            'NORM': 0, 'MI': 1, 'STTC': 2, 'CD': 3, 'HYP': 4
        }
        
        # All SCP codes for multi-label
        all_scp_codes = set()
        for scp_dict in self.df.scp_codes_dict:
            all_scp_codes.update(scp_dict.keys())
        self.scp_to_idx = {scp: idx for idx, scp in enumerate(sorted(all_scp_codes))}
        self.idx_to_scp = {idx: scp for scp, idx in self.scp_to_idx.items()}
        
        print(f"Found {len(self.scp_to_idx)} unique SCP codes")
        
    def __len__(self) -> int:
        return len(self.df)
    
    def _load_ecg_signal(self, idx: int) -> np.ndarray:
        """Load ECG signal from WFDB format"""
        row = self.df.iloc[idx]
        filename = str(self.data_dir / row.filename_hr)
        
        try:
            # Load signal
            record = wfdb.rdsamp(filename)
            signal = record[0]  # Shape: (num_samples, 12)
            
            # Normalize to fixed length
            target_length = Config.SIGNAL_LENGTH
            current_length = signal.shape[0]
            
            if current_length < target_length:
                # Pad if too short
                padding = target_length - current_length
                signal = np.pad(signal, ((0, padding), (0, 0)), mode='edge')
            elif current_length > target_length:
                # Truncate if too long
                signal = signal[:target_length]
            
            # Transpose to (12, 5000)
            signal = signal.T
            
            # Normalize per lead (z-score)
            signal = (signal - signal.mean(axis=1, keepdims=True)) / (signal.std(axis=1, keepdims=True) + 1e-8)
            
            return signal.astype(np.float32)
        
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            # Return zeros if loading fails
            return np.zeros((12, Config.SIGNAL_LENGTH), dtype=np.float32)
    
    def _generate_report(self, row: pd.Series) -> str:
        """Generate text report from structured data"""
        # Use actual PTB-XL report_en if available
        if 'report_en' in row.index and pd.notna(row.report_en) and str(row.report_en).strip():
            return str(row.report_en).strip()
        
        # Otherwise generate from available data
        report_parts = []
        
        # Age and sex
        age = int(row.age) if pd.notna(row.age) else 0
        sex = 'Male' if row.sex == 1 else 'Female'
        report_parts.append(f"{age}-year-old {sex}.")
        
        # SCP codes with descriptions
        scp_codes = row.scp_codes_dict
        if scp_codes:
            findings = []
            for scp_code, likelihood in sorted(scp_codes.items(), key=lambda x: -x[1]):
                if likelihood >= 50:  # Only include likely findings
                    if scp_code in self.scp_df.index:
                        desc = self.scp_df.loc[scp_code, 'description']
                        findings.append(desc)
            
            if findings:
                report_parts.append(f"{', '.join(findings[:3])}.")
        
        return ' '.join(report_parts) if report_parts else "Normal ECG"
    
    def _get_diagnostic_label(self, row: pd.Series) -> int:
        """Get primary diagnostic class (superclass)"""
        scp_codes = row.scp_codes_dict
        
        # Priority order for overlapping diagnoses
        priority = ['MI', 'STTC', 'CD', 'HYP', 'NORM']
        
        for diag in priority:
            if diag in scp_codes:
                return self.superclass_map[diag]
        
        return self.superclass_map['NORM']  # Default to normal
    
    def _get_multilabel_vector(self, row: pd.Series) -> np.ndarray:
        """Get multi-hot vector for all SCP codes"""
        vector = np.zeros(len(self.scp_to_idx), dtype=np.float32)
        
        scp_codes = row.scp_codes_dict
        for scp_code, likelihood in scp_codes.items():
            if scp_code in self.scp_to_idx and likelihood >= 50:
                idx = self.scp_to_idx[scp_code]
                vector[idx] = likelihood / 100.0  # Normalize to [0, 1]
        
        return vector
    
    def _get_numeric_measurements(self, row: pd.Series) -> np.ndarray:
        """Get numeric regression targets - PTB-XL doesn't have separate columns for these"""
        # PTB-XL doesn't provide individual interval measurements
        # Return zeros as placeholders (this task may need to be disabled for PTB-XL)
        measurements = np.zeros(len(Config.REGRESSION_TARGETS), dtype=np.float32)
        return measurements
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample"""
        row = self.df.iloc[idx]
        
        # Load ECG signal
        ecg_signal = self._load_ecg_signal(idx)
        
        sample = {
            'ecg_signal': torch.from_numpy(ecg_signal),
            'ecg_id': torch.tensor(row.name, dtype=torch.long),
        }
        
        # Add report
        if self.return_reports:
            report = self._generate_report(row)
            sample['report'] = report
        
        # Add labels
        if self.return_labels:
            # Diagnostic class
            sample['diagnostic_label'] = torch.tensor(
                self._get_diagnostic_label(row), 
                dtype=torch.long
            )
            
            # Multi-label SCP codes
            sample['multilabel_vector'] = torch.from_numpy(
                self._get_multilabel_vector(row)
            )
        
        # Add numeric measurements
        if self.return_numeric:
            sample['numeric_targets'] = torch.from_numpy(
                self._get_numeric_measurements(row)
            )
        
        return sample


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for batching"""
    collated = {}
    
    # Stack tensors
    for key in ['ecg_signal', 'ecg_id', 'diagnostic_label', 'multilabel_vector', 'numeric_targets']:
        if key in batch[0]:
            collated[key] = torch.stack([item[key] for item in batch])
    
    # Keep reports as list of strings
    if 'report' in batch[0]:
        collated['report'] = [item['report'] for item in batch]
    
    return collated


def get_dataloader(split: str, 
                   batch_size: int,
                   shuffle: bool = True,
                   **kwargs) -> DataLoader:
    """Create dataloader for a split"""
    dataset = PTBXLDataset(split=split, **kwargs)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        collate_fn=collate_fn,
        drop_last=(split == 'train')  # Drop last incomplete batch for training
    )


if __name__ == "__main__":
    # Test data loading
    Config.create_dirs()
    
    print("Testing data loader...")
    loader = get_dataloader('train', batch_size=4)
    
    batch = next(iter(loader))
    print("\nBatch contents:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}, dtype={value.dtype}")
        else:
            print(f"  {key}: {type(value)}, length={len(value)}")
    
    print("\nSample report:")
    print(batch['report'][0])
    print("\nData loading successful!")
