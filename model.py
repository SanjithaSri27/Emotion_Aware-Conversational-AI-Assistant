# src/model.py — CNN + Bidirectional LSTM + Attention emotion classifier

import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionLayer(nn.Module):
    """Scaled dot-product attention over LSTM time steps."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden*2)
        scores = self.attn(lstm_output).squeeze(-1)       # (batch, seq_len)
        weights = F.softmax(scores, dim=1).unsqueeze(1)  # (batch, 1, seq_len)
        context = torch.bmm(weights, lstm_output).squeeze(1) # (batch, hidden*2)
        return context, weights.squeeze(1)

class EmotionCNNLSTM(nn.Module):
    """
    CNN extracts local spectral patterns from MFCC.
    BiLSTM captures temporal emotion dynamics.
    Attention focuses on emotion-relevant frames.
    """
    def __init__(self, n_mfcc=40, n_classes=8, lstm_hidden=128, dropout=0.3):
        super().__init__()
        
        # CNN backbone: extract local spectral features
        self.cnn = nn.Sequential(
            nn.Conv1d(n_mfcc, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)  # halve time axis → (128, 64)
        )
        
        # Bidirectional LSTM: temporal emotion modeling
        self.lstm = nn.LSTM(
            input_size=128, hidden_size=lstm_hidden,
            num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout
        )
        
        self.attention = AttentionLayer(lstm_hidden)
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x):
        # x: (batch, n_mfcc, time) → e.g. (32, 40, 128)
        cnn_out = self.cnn(x)                      # (32, 128, 64)
        cnn_out = cnn_out.permute(0, 2, 1)        # (32, 64, 128) — (B, T, F)
        
        lstm_out, _ = self.lstm(cnn_out)           # (32, 64, 256)
        context, attn_weights = self.attention(lstm_out)  # (32, 256)
        
        logits = self.classifier(context)          # (32, 8)
        return logits, attn_weights


if __name__ == "__main__":
    model = EmotionCNNLSTM()
    dummy = torch.randn(4, 40, 128)
    out, attn = model(dummy)
    print(f"Output: {out.shape}, Attention: {attn.shape}")  # (4,8), (4,64)
    