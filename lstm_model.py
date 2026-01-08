"""
LSTM-based Language Model for ECG Report Generation
Uses the same custom BPE tokenizer as GPT-2 model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast
import numpy as np
from torch.utils.data import Dataset, DataLoader


class LSTMLanguageModel(nn.Module):
    """
    LSTM-based decoder for text generation
    Can use the same custom tokenizer as GPT-2
    """
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=512, num_layers=2, dropout=0.3):
        super(LSTMLanguageModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, input_ids, hidden=None):
        """
        Args:
            input_ids: (batch_size, seq_len)
            hidden: Optional hidden state tuple (h, c)
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            hidden: Updated hidden state
        """
        # Embed tokens
        embedded = self.embedding(input_ids)  # (batch, seq_len, embedding_dim)
        embedded = self.dropout(embedded)
        
        # Pass through LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)  # (batch, seq_len, hidden_dim)
        lstm_out = self.dropout(lstm_out)
        
        # Project to vocabulary
        logits = self.fc(lstm_out)  # (batch, seq_len, vocab_size)
        
        return logits, hidden
    
    def init_hidden(self, batch_size, device):
        """Initialize hidden state"""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)


class ECGDataset(Dataset):
    """Dataset for ECG reports using custom tokenizer"""
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        
        # For language modeling: input is text, target is shifted by 1
        # Input: [BOS, token1, token2, ...]
        # Target: [token1, token2, ..., EOS]
        return {
            'input_ids': input_ids[:-1],  # All but last
            'labels': input_ids[1:]       # All but first (shifted)
        }


def train_lstm_model(model, dataloader, optimizer, criterion, device, epoch):
    """Training loop for one epoch"""
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits, _ = model(input_ids)
        
        # Reshape for loss calculation
        # logits: (batch, seq_len, vocab_size) -> (batch * seq_len, vocab_size)
        # labels: (batch, seq_len) -> (batch * seq_len)
        loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        if (batch_idx + 1) % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx+1}/{len(dataloader)}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def generate_text_lstm(model, tokenizer, prompt, max_length=100, temperature=0.8, device='cpu'):
    """
    Generate text using trained LSTM model
    Uses same interface as GPT-2 generation
    """
    model.eval()
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    generated = input_ids[0].tolist()
    
    # Initialize hidden state
    hidden = model.init_hidden(1, device)
    
    with torch.no_grad():
        for _ in range(max_length):
            # Get logits for last token
            current_input = torch.tensor([[generated[-1]]]).to(device)
            logits, hidden = model(current_input, hidden)
            
            # Apply temperature
            logits = logits[0, -1, :] / temperature
            
            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            
            # Stop if EOS token
            if next_token == tokenizer.eos_token_id:
                break
            
            generated.append(next_token)
    
    # Decode
    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    return generated_text


# Example usage
if __name__ == "__main__":
    # Load custom tokenizer
    print("Loading custom BPE tokenizer...")
    custom_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file="models/ptbxl_bpe_tokenizer.json",
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        mask_token="<mask>"
    )
    
    vocab_size = custom_tokenizer.vocab_size
    print(f"Vocabulary size: {vocab_size}")
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = LSTMLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=2,
        dropout=0.3
    ).to(device)
    
    print(f"Model initialized with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Load training data
    print("\nLoading training data...")
    with open("processed_data/ptbxl_preprocessed.txt", "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(texts)} ECG reports")
    
    # Create dataset and dataloader
    dataset = ECGDataset(texts, custom_tokenizer, max_length=128)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=custom_tokenizer.pad_token_id)
    
    # Train
    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60)
    
    num_epochs = 10
    for epoch in range(1, num_epochs + 1):
        avg_loss = train_lstm_model(model, dataloader, optimizer, criterion, device, epoch)
        print(f"Epoch {epoch}/{num_epochs} - Average Loss: {avg_loss:.4f}")
        
        # Generate sample every 2 epochs
        if epoch % 2 == 0:
            print("\nGenerating sample:")
            sample_prompt = "sinus rhythm"
            generated = generate_text_lstm(model, custom_tokenizer, sample_prompt, max_length=50, device=device)
            print(f"Prompt: '{sample_prompt}'")
            print(f"Generated: {generated}")
            print("-"*60)
    
    # Save model
    print("\nSaving model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'embedding_dim': 256,
        'hidden_dim': 512,
        'num_layers': 2
    }, 'models/lstm_ecg_model.pt')
    
    print("✅ Training complete!")
    
    # Test generation
    print("\n" + "="*60)
    print("Testing Generation")
    print("="*60)
    
    test_prompts = [
        "sinus rhythm",
        "atrial fibrillation",
        "normal ekg",
        "st elevation"
    ]
    
    for prompt in test_prompts:
        generated = generate_text_lstm(model, custom_tokenizer, prompt, max_length=80, temperature=0.7, device=device)
        print(f"\nPrompt: '{prompt}'")
        print(f"Generated: {generated}")
