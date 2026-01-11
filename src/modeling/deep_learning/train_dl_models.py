import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ============================
# Paths
# ============================
TRAIN_FILE = './data/processed/atm_train.json'
EVAL_FILE = './data/processed/atm_eval.json'
FUTURE_FILE = './data/processed/atm_future.json'

PRED_DIR = './outputs/predictions/'
PLOT_DIR = './outputs/plots/'
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

TARGET_COL = 'totalNumberTransaction'
BATCH_SIZE = 64
EPOCHS = 50
LR = 0.001

# ============================
# Dataset class
# ============================
class ATMDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        else:
            return self.X[idx]

# ============================
# Simple Feedforward Model
# ============================
class FeedForwardNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.layers(x)

# ============================
# Load data
# ============================
def load_data(file_path, target_col=None):
    df = pd.read_json(file_path, lines=True)
    if target_col is not None and target_col in df.columns:
        y = df[target_col].values
        X = df.drop(columns=[target_col])
        return X, y
    else:
        X = df
        return X, None

print("Loading datasets...")
X_train, y_train = load_data(TRAIN_FILE, TARGET_COL)
X_eval, y_eval = load_data(EVAL_FILE, TARGET_COL)
X_future, _ = load_data(FUTURE_FILE)  # future predictions

# ============================
# Feature scaling
# ============================
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_eval = pd.DataFrame(scaler.transform(X_eval), columns=X_eval.columns)
X_future = pd.DataFrame(scaler.transform(X_future), columns=X_future.columns)

train_dataset = ATMDataset(X_train, y_train)
eval_dataset = ATMDataset(X_eval, y_eval)
future_dataset = ATMDataset(X_future)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE)
future_loader = DataLoader(future_dataset, batch_size=BATCH_SIZE)

# ============================
# Model, loss, optimizer
# ============================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FeedForwardNN(X_train.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ============================
# Training loop
# ============================
print("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device).unsqueeze(1)
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * X_batch.size(0)
    epoch_loss = running_loss / len(train_loader.dataset)

    # Eval
    model.eval()
    with torch.no_grad():
        y_eval_pred = []
        y_eval_true = []
        for X_batch, y_batch in eval_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device).unsqueeze(1)
            preds = model(X_batch)
            y_eval_pred.append(preds.cpu().numpy())
            y_eval_true.append(y_batch.cpu().numpy())
        y_eval_pred = np.vstack(y_eval_pred)
        y_eval_true = np.vstack(y_eval_true)
        rmse = np.sqrt(np.mean((y_eval_pred - y_eval_true)**2))
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss:.4f} - Eval RMSE: {rmse:.4f}")

# ============================
# Future prediction
# ============================
model.eval()
future_preds = []
with torch.no_grad():
    for X_batch in future_loader:
        X_batch = X_batch.to(device)
        preds = model(X_batch)
        future_preds.append(preds.cpu().numpy())
future_preds = np.vstack(future_preds)

future_pred_df = pd.DataFrame(future_preds, columns=[TARGET_COL])
future_pred_df.to_csv(os.path.join(PRED_DIR, "dl_future_predictions.csv"), index=False)
print(f"Future predictions saved to: {os.path.join(PRED_DIR, 'dl_future_predictions.csv')}")

# ============================
# Plot first 100 future predictions
# ============================
plt.figure(figsize=(12,6))
plt.plot(future_preds[:100], marker='o', linestyle='-', label='Predicted Transactions')
plt.title("Future ATM Transaction Predictions (First 100 samples)")
plt.xlabel("Sample Index")
plt.ylabel("Predicted Transaction Count")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "dl_future_predictions.png"))
plt.close()
print(f"Prediction plot saved to: {os.path.join(PLOT_DIR, 'dl_future_predictions.png')}")
