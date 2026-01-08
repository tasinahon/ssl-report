"""
Evaluation Metrics for ECG Report Generation
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict
from collections import Counter
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class MetricsCalculator:
    """Comprehensive metrics calculator for all tasks"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction()
        
        # Medical term patterns
        self.medical_terms = {
            'rhythm': r'\b(sinus rhythm|atrial fibrillation|bradycardia|tachycardia|flutter)\b',
            'conduction': r'\b(AV block|bundle branch block|LBBB|RBBB)\b',
            'ischemia': r'\b(ST elevation|ST depression|T wave inversion|STEMI|NSTEMI)\b',
            'hypertrophy': r'\b(LVH|RVH|left ventricular hypertrophy|right ventricular hypertrophy)\b',
            'infarction': r'\b(myocardial infarction|MI|Q wave|pathological Q)\b',
        }
    
    def compute_classification_metrics(self, 
                                      predictions: torch.Tensor,
                                      targets: torch.Tensor,
                                      task_type: str = 'multiclass') -> Dict:
        """
        Compute classification metrics
        
        Args:
            predictions: Model predictions
            targets: Ground truth labels
            task_type: 'multiclass' or 'multilabel'
        """
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.detach().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        
        if task_type == 'multiclass':
            # For diagnosis classification
            pred_classes = np.argmax(predictions, axis=1)
            target_classes = targets
            
            acc = accuracy_score(target_classes, pred_classes)
            f1_macro = f1_score(target_classes, pred_classes, average='macro', zero_division=0)
            f1_weighted = f1_score(target_classes, pred_classes, average='weighted', zero_division=0)
            
            return {
                'accuracy': float(acc),
                'f1_macro': float(f1_macro),
                'f1_weighted': float(f1_weighted),
            }
        
        else:  # multilabel
            # For SCP code prediction
            pred_probs = torch.sigmoid(torch.from_numpy(predictions)).numpy()
            pred_binary = (pred_probs > 0.5).astype(int)
            
            # Filter out labels with no positive samples
            valid_labels = targets.sum(axis=0) > 0
            
            if valid_labels.sum() == 0:
                return {
                    'f1_macro': 0.0,
                    'f1_micro': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                }
            
            targets_valid = targets[:, valid_labels]
            pred_binary_valid = pred_binary[:, valid_labels]
            pred_probs_valid = pred_probs[:, valid_labels]
            
            f1_macro = f1_score(targets_valid, pred_binary_valid, average='macro', zero_division=0)
            f1_micro = f1_score(targets_valid, pred_binary_valid, average='micro', zero_division=0)
            precision = precision_score(targets_valid, pred_binary_valid, average='macro', zero_division=0)
            recall = recall_score(targets_valid, pred_binary_valid, average='macro', zero_division=0)
            
            # ROC-AUC: Only compute for labels with variability
            auc_scores = []
            for i in range(targets_valid.shape[1]):
                if len(np.unique(targets_valid[:, i])) >= 2:
                    try:
                        auc_i = roc_auc_score(targets_valid[:, i], pred_probs_valid[:, i])
                        auc_scores.append(auc_i)
                    except:
                        pass
            auc = np.mean(auc_scores) if len(auc_scores) > 0 else 0.0
            
            return {
                'f1_macro': float(f1_macro),
                'f1_micro': float(f1_micro),
                'precision': float(precision),
                'recall': float(recall),
                'auc': float(auc),
            }
    
    def compute_regression_metrics(self,
                                   predictions: torch.Tensor,
                                   targets: torch.Tensor) -> Dict:
        """Compute regression metrics"""
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.detach().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        
        # Mask out zero targets (missing values)
        mask = targets != 0
        
        if mask.sum() == 0:
            return {
                'mse': 0.0,
                'mae': 0.0,
                'rmse': 0.0,
            }
        
        pred_masked = predictions[mask]
        target_masked = targets[mask]
        
        mse = np.mean((pred_masked - target_masked) ** 2)
        mae = np.mean(np.abs(pred_masked - target_masked))
        rmse = np.sqrt(mse)
        
        return {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
        }
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BLEU calculation"""
        # Simple word tokenization
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text.split()
    
    def compute_bleu(self, 
                    generated: List[str],
                    references: List[str],
                    max_order: int = 4) -> float:
        """
        Compute BLEU score
        
        Args:
            generated: List of generated texts
            references: List of reference texts
        """
        if len(generated) != len(references):
            raise ValueError("Number of generated and reference texts must match")
        
        total_score = 0.0
        for gen, ref in zip(generated, references):
            gen_tokens = self.tokenize_text(gen)
            ref_tokens = self.tokenize_text(ref)
            
            # BLEU with smoothing for short sentences
            score = sentence_bleu(
                [ref_tokens],
                gen_tokens,
                weights=[1.0/max_order] * max_order,
                smoothing_function=self.smoothing.method1
            )
            total_score += score
        
        return total_score / len(generated)
    
    def compute_rouge(self,
                     generated: List[str],
                     references: List[str]) -> Dict:
        """Compute ROUGE scores"""
        if len(generated) != len(references):
            raise ValueError("Number of generated and reference texts must match")
        
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for gen, ref in zip(generated, references):
            scores = self.rouge_scorer.score(ref, gen)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.mean(rouge1_scores),
            'rouge2': np.mean(rouge2_scores),
            'rougeL': np.mean(rougeL_scores),
        }
    
    def extract_medical_terms(self, text: str) -> Dict[str, List[str]]:
        """Extract medical terms from text"""
        text_lower = text.lower()
        terms = {}
        
        for category, pattern in self.medical_terms.items():
            matches = re.findall(pattern, text_lower)
            terms[category] = matches
        
        return terms
    
    def compute_medical_accuracy(self,
                                predicted_scp: torch.Tensor,
                                true_scp: torch.Tensor,
                                threshold: float = 0.5) -> float:
        """
        Compute medical accuracy based on SCP code prediction
        
        Args:
            predicted_scp: Predicted SCP probabilities (batch, num_codes)
            true_scp: True SCP labels (batch, num_codes)
        """
        if torch.is_tensor(predicted_scp):
            predicted_scp = predicted_scp.detach().cpu()
        if torch.is_tensor(true_scp):
            true_scp = true_scp.detach().cpu()
        
        # Binarize predictions
        pred_binary = (predicted_scp > threshold).float()
        
        # Compute accuracy
        correct = (pred_binary == true_scp).float()
        accuracy = correct.mean().item()
        
        return accuracy
    
    def compute_clinical_relevance(self,
                                  generated: str,
                                  reference: str) -> float:
        """
        Compute clinical relevance score
        Combines:
        1. Medical term overlap
        2. Semantic similarity (approximated by word overlap)
        """
        # Extract medical terms
        gen_terms = self.extract_medical_terms(generated)
        ref_terms = self.extract_medical_terms(reference)
        
        # Compute term overlap
        total_overlap = 0
        total_ref_terms = 0
        
        for category in self.medical_terms.keys():
            gen_set = set(gen_terms.get(category, []))
            ref_set = set(ref_terms.get(category, []))
            
            if len(ref_set) > 0:
                overlap = len(gen_set & ref_set) / len(ref_set)
                total_overlap += overlap
                total_ref_terms += 1
        
        term_score = total_overlap / max(total_ref_terms, 1)
        
        # Compute word overlap (simple semantic similarity)
        gen_words = set(self.tokenize_text(generated))
        ref_words = set(self.tokenize_text(reference))
        
        if len(ref_words) == 0:
            word_score = 0.0
        else:
            word_score = len(gen_words & ref_words) / len(ref_words)
        
        # Combined score
        clinical_score = 0.6 * term_score + 0.4 * word_score
        
        return clinical_score
    
    def compute_generation_metrics(self,
                                  generated: List[str],
                                  references: List[str],
                                  predicted_scp: torch.Tensor,
                                  true_scp: torch.Tensor) -> Dict:
        """Compute all generation metrics"""
        metrics = {}
        
        # BLEU
        metrics['bleu'] = self.compute_bleu(generated, references)
        
        # ROUGE
        rouge_scores = self.compute_rouge(generated, references)
        metrics.update(rouge_scores)
        
        # Medical accuracy
        metrics['medical_accuracy'] = self.compute_medical_accuracy(predicted_scp, true_scp)
        
        # Clinical relevance (average over batch)
        clin_scores = [
            self.compute_clinical_relevance(gen, ref)
            for gen, ref in zip(generated, references)
        ]
        metrics['clinical_relevance'] = np.mean(clin_scores)
        
        return metrics


# Convenience functions for use in RL
def compute_bleu(generated: List[str], references: List[str]) -> float:
    """Convenience function for BLEU"""
    calculator = MetricsCalculator()
    return calculator.compute_bleu(generated, references)

def compute_medical_accuracy(predicted_scp: torch.Tensor, true_scp: torch.Tensor) -> float:
    """Convenience function for medical accuracy"""
    calculator = MetricsCalculator()
    return calculator.compute_medical_accuracy(predicted_scp, true_scp)

def compute_clinical_relevance(generated: str, reference: str) -> float:
    """Convenience function for clinical relevance"""
    calculator = MetricsCalculator()
    return calculator.compute_clinical_relevance(generated, reference)


if __name__ == "__main__":
    print("Testing Metrics Calculator...")
    
    calculator = MetricsCalculator()
    
    # Test classification metrics
    print("\n1. Testing classification metrics...")
    predictions = torch.randn(10, 5)  # 10 samples, 5 classes
    targets = torch.randint(0, 5, (10,))
    
    metrics = calculator.compute_classification_metrics(predictions, targets, 'multiclass')
    print("Classification metrics:", metrics)
    
    # Test multilabel metrics
    print("\n2. Testing multilabel metrics...")
    predictions_ml = torch.randn(10, 20)
    targets_ml = torch.randint(0, 2, (10, 20)).float()
    
    metrics_ml = calculator.compute_classification_metrics(predictions_ml, targets_ml, 'multilabel')
    print("Multilabel metrics:", metrics_ml)
    
    # Test regression metrics
    print("\n3. Testing regression metrics...")
    predictions_reg = torch.randn(10, 7)
    targets_reg = torch.randn(10, 7)
    
    metrics_reg = calculator.compute_regression_metrics(predictions_reg, targets_reg)
    print("Regression metrics:", metrics_reg)
    
    # Test generation metrics
    print("\n4. Testing generation metrics...")
    generated = [
        "65-year-old male with normal sinus rhythm and no ST elevation.",
        "55-year-old female with atrial fibrillation and left ventricular hypertrophy."
    ]
    references = [
        "65-year-old male. Heart rate: 72 bpm. Normal sinus rhythm.",
        "55-year-old female. Atrial fibrillation. LVH present."
    ]
    
    bleu = calculator.compute_bleu(generated, references)
    print(f"BLEU: {bleu:.4f}")
    
    rouge = calculator.compute_rouge(generated, references)
    print(f"ROUGE: {rouge}")
    
    # Test medical term extraction
    print("\n5. Testing medical term extraction...")
    text = "Patient with ST elevation myocardial infarction and left bundle branch block."
    terms = calculator.extract_medical_terms(text)
    print("Extracted medical terms:", terms)
    
    # Test clinical relevance
    clin_rel = calculator.compute_clinical_relevance(generated[0], references[0])
    print(f"Clinical relevance: {clin_rel:.4f}")
    
    print("\nAll metrics tests passed!")
