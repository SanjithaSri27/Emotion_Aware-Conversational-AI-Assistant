# src/train.py — Training loop with early stopping

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
from model import EmotionCNNLSTM

def load_data(processed_dir="data/processed"):
    X = np.load(f"{processed_dir}/features.npy")  # (N, 40, 128)
    y = np.load(f"{processed_dir}/labels.npy")    # (N,)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X, y)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    return random_split(dataset, [train_size, val_size])

def train(epochs=50, batch_size=32, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_ds, val_ds = load_data()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)
    
    model = EmotionCNNLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        correct = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                logits, _ = model(X_val)
                preds = logits.argmax(dim=1)
                correct += (preds == y_val).sum().item()
        
        val_acc = correct / len(val_ds)
        scheduler.step()
        
        print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/emotion_model.pt")
            print(f"  ✓ Saved new best model (acc={val_acc:.4f})")
    
    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train()