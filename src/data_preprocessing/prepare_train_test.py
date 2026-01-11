import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Paths
# -------------------------------
RAW_PROCESSED_PATH = './data/processed/atm_feature_engineered.json'
OUTPUT_DIR = './data/processed/'

TRAIN_FILE = os.path.join(OUTPUT_DIR, 'atm_train.json')
EVAL_FILE = os.path.join(OUTPUT_DIR, 'atm_eval.json')
TEST_FILE = os.path.join(OUTPUT_DIR, 'atm_test.json')
FUTURE_FILE = os.path.join(OUTPUT_DIR, 'atm_future.json')

# -------------------------------
# 1. Load processed feature-engineered dataset
# -------------------------------
if not os.path.exists(RAW_PROCESSED_PATH):
    raise FileNotFoundError(f"Processed file not found at {RAW_PROCESSED_PATH}")

df = pd.read_json(RAW_PROCESSED_PATH, lines=True)
print("Loaded processed dataset shape:", df.shape)

# -------------------------------
# 2. Define target and features
# -------------------------------
TARGET_COL = 'totalNumberTransaction'

EXCLUDE_COLS = [
    'atmId', 'atmName', 'atmCity', 'atmAddress',
    'day', 'transactionTime', 'ID', 'NAME', 'GraphIndex'
]

FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE_COLS + [TARGET_COL]]

# -------------------------------
# 2a. Generate network-aware features if missing
# -------------------------------
if 'transaction_to_capacity_ratio' not in df.columns:
    df['transaction_to_capacity_ratio'] = df[TARGET_COL] / df['capacity'].replace(0, np.nan)
if 'latency_to_capacity_ratio' not in df.columns:
    df['latency_to_capacity_ratio'] = df['avg_delay_ms'] / df['capacity'].replace(0, np.nan)
if 'weighted_latency' not in df.columns:
    df['weighted_latency'] = df['avg_delay_ms'] * df[TARGET_COL]

FEATURE_COLS += ['transaction_to_capacity_ratio', 'latency_to_capacity_ratio', 'weighted_latency']

# -------------------------------
# 2b. Convert non-numeric columns to numeric
# -------------------------------
for col in FEATURE_COLS:
    if df[col].dtype == 'object':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill any remaining NaNs and infinite values
df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

print("Feature matrix shape:", X.shape)
print("Target vector shape:", y.shape)

# -------------------------------
# 3. Train / Eval / Test split
# -------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

eval_size = 0.125  # ~10% of original
X_train, X_eval, y_train, y_eval = train_test_split(
    X_temp, y_temp, test_size=eval_size, random_state=42, shuffle=True
)

print("Train/Eval/Test shapes:", X_train.shape, X_eval.shape, X_test.shape)

# -------------------------------
# 4. Feature scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_eval_scaled = pd.DataFrame(scaler.transform(X_eval), columns=X_eval.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# -------------------------------
# 5. Save splits as JSON
# -------------------------------
train_df = pd.concat([X_train_scaled, y_train.reset_index(drop=True)], axis=1)
eval_df = pd.concat([X_eval_scaled, y_eval.reset_index(drop=True)], axis=1)
test_df = pd.concat([X_test_scaled, y_test.reset_index(drop=True)], axis=1)

train_df.to_json(TRAIN_FILE, orient='records', lines=True)
eval_df.to_json(EVAL_FILE, orient='records', lines=True)
test_df.to_json(TEST_FILE, orient='records', lines=True)

print(f"Train set saved to: {TRAIN_FILE} (shape: {train_df.shape})")
print(f"Eval set saved to: {EVAL_FILE} (shape: {eval_df.shape})")
print(f"Test set saved to: {TEST_FILE} (shape: {test_df.shape})")

# -------------------------------
# 6. Prepare future prediction input
# -------------------------------
# Example: use the last N rows as future prediction input
future_horizon = 10
X_future = X.tail(future_horizon)
X_future_scaled = pd.DataFrame(scaler.transform(X_future), columns=X_future.columns)
X_future_scaled.to_json(FUTURE_FILE, orient='records', lines=True)

print(f"Future prediction input saved to: {FUTURE_FILE} (shape: {X_future_scaled.shape})")
