import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# -------------------------------
# Paths
# -------------------------------
DATA_DIR = './data/processed/'
TRAIN_FILE = os.path.join(DATA_DIR, 'atm_train.json')
EVAL_FILE = os.path.join(DATA_DIR, 'atm_eval.json')
FUTURE_FILE = os.path.join(DATA_DIR, 'atm_future.json')

OUTPUT_DIR = './outputs/predictions/'
PLOT_DIR = './outputs/plots/'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

TARGET = 'totalNumberTransaction'

# -------------------------------
# Dataset Class
# -------------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, df, feature_cols, target_col=None, seq_len=1, future=False):
        self.X = df[feature_cols].values.astype(np.float32)
        self.seq_len = seq_len
        self.future = future
        
        if not future and target_col is not None and target_col in df.columns:
            self.y = df[target_col].values.astype(np.float32)
        else:
            self.y = None  # future data

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.seq_len]

        if not self.future:
            y_seq = self.y[idx + self.seq_len - 1]
            return torch.tensor(x_seq), torch.tensor(y_seq)
        else:
            # FIX: return dummy tensor instead of None
            return torch.tensor(x_seq), torch.tensor([-1.0])


# -------------------------------
# LSTM Model
# -------------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze()


# -------------------------------
# Load & Preprocess Data
# -------------------------------
def load_data(file_path, target_col=None):
    df = pd.read_json(file_path, lines=True)
    feature_cols = [col for col in df.columns if col != target_col]
    
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    return df, feature_cols


train_df, FEATURES = load_data(TRAIN_FILE, target_col=TARGET)
eval_df, _ = load_data(EVAL_FILE, target_col=TARGET)
future_df, _ = load_data(FUTURE_FILE, target_col=None)

print(f"Train shape: {train_df.shape}, Eval shape: {eval_df.shape}, Future shape: {future_df.shape}")
print(f"Using {len(FEATURES)} features: {FEATURES}")

# -------------------------------
# Parameters
# -------------------------------
SEQ_LEN = 3
BATCH_SIZE = 64
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Datasets & Loaders
# -------------------------------
train_dataset = TimeSeriesDataset(train_df, FEATURES, TARGET, seq_len=SEQ_LEN)
eval_dataset = TimeSeriesDataset(eval_df, FEATURES, TARGET, seq_len=SEQ_LEN)
future_dataset = TimeSeriesDataset(future_df, FEATURES, target_col=None, seq_len=SEQ_LEN, future=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)
future_loader = DataLoader(future_dataset, batch_size=1, shuffle=False)

# -------------------------------
# Model Setup
# -------------------------------
model = LSTMModel(input_dim=len(FEATURES)).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# Training Loop
# -------------------------------
for epoch in tqdm(range(EPOCHS), desc="Training Epochs"):
    model.train()
    epoch_loss = 0

    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    # Evaluation
    model.eval()
    eval_preds = []
    eval_targets = []

    with torch.no_grad():
        for x_batch, y_batch in eval_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            preds = model(x_batch)
            eval_preds.append(preds.cpu())
            eval_targets.append(y_batch.cpu())

    eval_preds = torch.cat(eval_preds)
    eval_targets = torch.cat(eval_targets)
    rmse = torch.sqrt(criterion(eval_preds, eval_targets))

    if epoch % 10 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss/len(train_loader):.4f} - Eval RMSE: {rmse:.4f}")

# -------------------------------
# Future Predictions
# -------------------------------
print("Predicting future transactions...")
model.eval()
future_preds = []

with torch.no_grad():
    for x_batch, dummy in future_loader:
        x_batch = x_batch.to(DEVICE)
        pred = model(x_batch)
        future_preds.append(pred.cpu().item())

# align output
future_df_result = future_df.iloc[SEQ_LEN - 1:].copy()
future_df_result["predicted_transactions"] = future_preds[: len(future_df_result)]

output_path = os.path.join(OUTPUT_DIR, "lstm_future_predictions.csv")
future_df_result.to_csv(output_path, index=False)

print(f"Future predictions saved to {output_path}")

# -------------------------------
# Plot
# -------------------------------
plt.figure(figsize=(10, 4))
plt.plot(future_df_result["predicted_transactions"], marker="o")
plt.title("Future ATM Transactions Prediction")
plt.xlabel("Index")
plt.ylabel("Predicted Transactions")
plt.grid()
plot_path = os.path.join(PLOT_DIR, "lstm_future_predictions.png")
plt.savefig(plot_path)
plt.close()

print(f"Prediction plot saved to {plot_path}")
