import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from tqdm import tqdm

# -------------------------------
# Paths
# -------------------------------
DATA_DIR = './data/processed'
TRAIN_FILE = os.path.join(DATA_DIR, 'atm_train.json')
EVAL_FILE = os.path.join(DATA_DIR, 'atm_eval.json')
FUTURE_FILE = os.path.join(DATA_DIR, 'atm_future.json')

PRED_OUTPUT = './outputs/predictions/lstm_future_predictions.csv'
PLOT_OUTPUT = './outputs/plots/lstm_future_predictions.png'

# -------------------------------
# Parameters
# -------------------------------
SEQ_LEN = 5
BATCH_SIZE = 32
EPOCHS = 50
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------------
# Dataset
# -------------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, df, features, target, seq_len=SEQ_LEN):
        self.X = df[features].values
        self.seq_len = seq_len
        self.target = target
        if target in df.columns:
            self.y = df[target].values
        else:
            self.y = None

    def __len__(self):
        if self.y is not None:
            return len(self.X) - self.seq_len + 1
        else:
            return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx+self.seq_len]
        if self.y is not None:
            y_seq = self.y[idx+self.seq_len-1]
            return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_seq, dtype=torch.float32)
        else:
            return torch.tensor(x_seq, dtype=torch.float32)

# -------------------------------
# Model
# -------------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(LSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze()

# -------------------------------
# Load data
# -------------------------------
def load_data(file_path, target_col='totalNumberTransaction'):
    df = pd.read_json(file_path, lines=True)
    features = [c for c in df.columns if c != target_col]
    target_present = target_col in df.columns
    return df, features, target_present

print("Loading datasets...")
train_df, FEATURES, _ = load_data(TRAIN_FILE)
eval_df, _, _ = load_data(EVAL_FILE)
future_df, FUTURE_FEATURES, _ = load_data(FUTURE_FILE, target_col='totalNumberTransaction')

print(f"Train shape: {train_df.shape}, Eval shape: {eval_df.shape}, Future shape: {future_df.shape}")
print(f"Using {len(FEATURES)} features: {FEATURES}")

# -------------------------------
# Dataset and Dataloader
# -------------------------------
train_dataset = TimeSeriesDataset(train_df, FEATURES, 'totalNumberTransaction', seq_len=SEQ_LEN)
eval_dataset = TimeSeriesDataset(eval_df, FEATURES, 'totalNumberTransaction', seq_len=SEQ_LEN)
future_dataset = TimeSeriesDataset(future_df, FEATURES, target=None, seq_len=SEQ_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)
future_loader = DataLoader(future_dataset, batch_size=BATCH_SIZE, shuffle=False)

# -------------------------------
# Model, Loss, Optimizer
# -------------------------------
model = LSTMRegressor(input_dim=len(FEATURES)).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -------------------------------
# Training Loop
# -------------------------------
print("Starting training...")
for epoch in tqdm(range(1, EPOCHS + 1), desc="Training Epochs"):
    model.train()
    train_losses = []

    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    # Evaluation
    model.eval()
    eval_preds, eval_targets = [], []
    with torch.no_grad():
        for x_batch, y_batch in eval_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            preds = model(x_batch)
            eval_preds.extend(preds.cpu().numpy())
            eval_targets.extend(y_batch.cpu().numpy())

    rmse = np.sqrt(np.mean((np.array(eval_preds) - np.array(eval_targets))**2))
    if epoch % 10 == 0 or epoch == 1 or epoch == EPOCHS:
        print(f"Epoch {epoch}/{EPOCHS} - Loss: {np.mean(train_losses):.4f} - Eval RMSE: {rmse:.4f}")

# -------------------------------
# Future Prediction
# -------------------------------
print("Predicting future transactions...")
model.eval()
future_preds = [np.nan] * (SEQ_LEN - 1)  # pad first seq_len-1 rows

with torch.no_grad():
    for x_batch in future_loader:
        x_batch = x_batch.to(DEVICE)
        preds = model(x_batch)
        preds_np = preds.cpu().numpy()
        if preds_np.ndim == 0:
            preds_np = np.array([preds_np])
        future_preds.extend(preds_np)

# Align with original future_df
future_df_result = future_df.copy()
future_df_result['predicted_transactions'] = future_preds[:len(future_df)]
future_df_result.to_csv(PRED_OUTPUT, index=False)
print(f"Future predictions saved to: {PRED_OUTPUT}")

# -------------------------------
# Plot predictions
# -------------------------------
plt.figure(figsize=(10, 6))
plt.plot(future_df_result['predicted_transactions'], marker='o', label='Predicted Transactions')
plt.title("Future ATM Transactions Prediction (LSTM)")
plt.xlabel("Sample Index")
plt.ylabel("Transaction Count")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_OUTPUT)
plt.close()
print(f"Prediction plot saved to: {PLOT_OUTPUT}")
