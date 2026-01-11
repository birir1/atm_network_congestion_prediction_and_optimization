import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ============================
# Paths
# ============================
TRAIN_PATH = './data/processed/atm_train.json'
EVAL_PATH = './data/processed/atm_eval.json'
TEST_PATH = './data/processed/atm_test.json'
FUTURE_PATH = './data/processed/atm_future.json'

OUTPUT_PRED_PATH = 'outputs/predictions/baseline_predictions_eval_network.csv'
OUTPUT_METRICS_PATH = 'outputs/metrics/baseline_metrics_eval_network.csv'
OUTPUT_FUTURE_PATH = 'outputs/predictions/future_predictions_network.csv'
OUTPUT_PLOT_PATH = 'outputs/plots/baseline_model_predictions_eval_network.png'

os.makedirs("outputs/predictions", exist_ok=True)
os.makedirs("outputs/metrics", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

# ============================
# Load datasets
# ============================
train_df = pd.read_json(TRAIN_PATH, lines=True)
eval_df = pd.read_json(EVAL_PATH, lines=True)
test_df = pd.read_json(TEST_PATH, lines=True)
future_df = pd.read_json(FUTURE_PATH, lines=True)

TARGET = 'totalNumberTransaction'
FEATURES = [c for c in train_df.columns if c != TARGET]

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_eval = eval_df[FEATURES]
y_eval = eval_df[TARGET]

X_future = future_df[FEATURES]

print(f"Training on {X_train.shape[0]} samples with {X_train.shape[1]} features")
print(f"Evaluating on {X_eval.shape[0]} samples")
print(f"Future prediction input: {X_future.shape[0]} samples")

# ============================
# Train models
# ============================
print("\nTraining Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, y_train)

print("Training Random Forest...")
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=14,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# ============================
# Evaluate on Eval set
# ============================
lr_eval_preds = lr.predict(X_eval)
rf_eval_preds = rf.predict(X_eval)

metrics = {
    "Model": ["LinearRegression", "RandomForest"],
    "MSE": [
        mean_squared_error(y_eval, lr_eval_preds),
        mean_squared_error(y_eval, rf_eval_preds)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_eval, lr_eval_preds)),
        np.sqrt(mean_squared_error(y_eval, rf_eval_preds))
    ],
    "R2": [
        r2_score(y_eval, lr_eval_preds),
        r2_score(y_eval, rf_eval_preds)
    ]
}

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(OUTPUT_METRICS_PATH, index=False)
print("\n=== PERFORMANCE METRICS (Eval Set, Network-aware) ===")
print(metrics_df)

# ============================
# Save Eval predictions
# ============================
pred_df = pd.DataFrame({
    "y_true": y_eval.values,
    "y_pred_LR": lr_eval_preds,
    "y_pred_RF": rf_eval_preds
})
pred_df.to_csv(OUTPUT_PRED_PATH, index=False)
print(f"\nEval predictions saved to: {OUTPUT_PRED_PATH}")

# ============================
# Plot predictions
# ============================
plt.figure(figsize=(14, 6))
sample_size = min(300, len(y_eval))
plt.plot(y_eval.values[:sample_size], label="True", linewidth=2)
plt.plot(lr_eval_preds[:sample_size], label="Linear Regression")
plt.plot(rf_eval_preds[:sample_size], label="Random Forest")
plt.title("Network-aware Baseline Predictions on Eval Set (First 300 Samples)")
plt.xlabel("Sample Index")
plt.ylabel("Transaction Count")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH)
plt.close()
print(f"Prediction plot saved to: {OUTPUT_PLOT_PATH}")

# ============================
# Predict future transactions
# ============================
lr_future_preds = lr.predict(X_future)
rf_future_preds = rf.predict(X_future)

future_pred_df = pd.DataFrame({
    "y_pred_LR": lr_future_preds,
    "y_pred_RF": rf_future_preds
})
future_pred_df.to_csv(OUTPUT_FUTURE_PATH, index=False)
print(f"Future predictions saved to: {OUTPUT_FUTURE_PATH}")

print("\nBaseline training, evaluation, and future prediction completed successfully!")
