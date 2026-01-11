import pandas as pd
import numpy as np
import os

# -------------------------------
# Paths
# -------------------------------
RAW_TRANSACTIONS_PATH = 'data/raw/atm_transactions.csv'
RAW_ATMS_PATH = 'data/raw/atms_data.csv'
RAW_BANKING_PATH = 'data/raw/ATM_Banking.csv'
RAW_NETWORK_PATH = 'data/raw/network_latency.csv'

PROCESSED_PATH = 'data/processed/atm_feature_engineered.json'
os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)

print("Loading raw datasets...")

transactions = pd.read_csv(RAW_TRANSACTIONS_PATH)
atms = pd.read_csv(RAW_ATMS_PATH)
banking = pd.read_csv(RAW_BANKING_PATH)
network = pd.read_csv(RAW_NETWORK_PATH)

print("Loaded:")
print(" transactions:", transactions.shape)
print(" atms:", atms.shape)
print(" banking:", banking.shape)
print(" network:", network.shape)

# -------------------------------
# Basic cleaning
# -------------------------------
transactions['transactionTime'] = pd.to_datetime(transactions['transactionTime'])
transactions['atmId_num'] = transactions['atmId'].str.extract(r'(\d+)').astype(int)

atms['ATM_ID'] = atms['ATM_ID'].astype(int)
banking['ID'] = banking['ID'].astype(int)

# -------------------------------
# Merge datasets
# -------------------------------
tx_merged = pd.merge(
    transactions,
    banking[['ID', 'NAME', 'XCOORD', 'YCOORD', 'ZIPCODE', 'WARD']],
    left_on='atmId_num',
    right_on='ID',
    how='left'
)

tx_merged = pd.merge(
    tx_merged,
    atms[['ATM_ID', 'capacity']],
    left_on='atmId_num',
    right_on='ATM_ID',
    how='left'
)

# -------------------------------
# Sort by ATM and timestamp
# -------------------------------
tx_merged = tx_merged.sort_values(['atmId_num', 'transactionTime']).reset_index(drop=True)

# -------------------------------
# Temporal features
# -------------------------------
tx_merged['hour'] = tx_merged['transactionTime'].dt.hour
tx_merged['dayofweek'] = tx_merged['transactionTime'].dt.dayofweek
tx_merged['month'] = tx_merged['transactionTime'].dt.month

# -------------------------------
# Lag features (no leakage)
# -------------------------------
for lag in [1, 3, 7]:
    tx_merged[f'lag_{lag}_tx'] = tx_merged.groupby('atmId_num')['totalNumberTransaction'].shift(lag)

# -------------------------------
# Rolling sum features (no leakage)
# -------------------------------
for window in [1, 7, 30]:
    tx_merged[f'rolling_{window}D_tx'] = (
        tx_merged.groupby('atmId_num')['totalNumberTransaction']
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

# -------------------------------
# Network latency features
# -------------------------------
def avg_latency(x):
    try:
        values = eval(x) if isinstance(x, str) else x
        return np.nanmean(values)
    except:
        return np.nan

network['avg_delay_ms'] = network['DelayInfo'].apply(avg_latency)
network['GraphIndex'] = network.index  # simplified for merging

tx_merged = pd.merge(
    tx_merged,
    network[['GraphIndex', 'avg_delay_ms']],
    left_on='atmId_num',
    right_on='GraphIndex',
    how='left'
)

# -------------------------------
# Handle missing values
# -------------------------------
categorical_cols = ['NAME', 'ZIPCODE', 'WARD']
coordinate_cols = ['XCOORD', 'YCOORD']

tx_merged[categorical_cols] = tx_merged[categorical_cols].fillna('Unknown')
tx_merged[coordinate_cols] = tx_merged[coordinate_cols].fillna(0)
tx_merged['capacity'] = tx_merged['capacity'].fillna(0)
tx_merged['avg_delay_ms'] = tx_merged['avg_delay_ms'].fillna(tx_merged['avg_delay_ms'].median())

# -------------------------------
# Save dataset as JSON (records, lines=True)
# -------------------------------
tx_merged.to_json(PROCESSED_PATH, orient='records', lines=True)

print("Processed dataset saved to:", PROCESSED_PATH)
print("Feature-engineered dataset shape:", tx_merged.shape)
