import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# -------------------------------
# 0. Paths
# -------------------------------
TRAIN_PATH = 'data/processed/atm_train.json'
TEST_PATH = 'data/processed/atm_test.json'
OUTPUT_PATH = 'outputs/predictions/'
PLOT_PATH = 'outputs/plots/'

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(PLOT_PATH, exist_ok=True)

# -------------------------------
# 1. Load train/test datasets
# -------------------------------
train_df = pd.read_json(TRAIN_PATH, lines=True)
test_df = pd.read_json(TEST_PATH, lines=True)
print("Loaded train shape:", train_df.shape)
print("Loaded test shape:", test_df.shape)

# -------------------------------
# 2. Feature-target separation
# -------------------------------
TARGET = 'totalNumberTransaction'

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Feature matrix shape:", X_train.shape)
print("Target vector shape:", y_train.shape)

# -------------------------------
# 3. Handle missing values
# -------------------------------
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# -------------------------------
# 4. Data scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)
print("Scaled feature matrix shape:", X_train_scaled.shape)

# -------------------------------
# 5. Train baseline models
# -------------------------------
models = {
    'LinearRegression': LinearRegression(),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}
baseline_preds = pd.DataFrame({'y_true': y_test})

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results[name] = {'MSE': mse, 'R2': r2}
    baseline_preds[f'y_pred_{name}'] = preds
    print(f"{name} -> MSE: {mse:.2f}, R2: {r2:.3f}")

# -------------------------------
# 6. Save baseline predictions
# -------------------------------
baseline_preds.to_csv(os.path.join(OUTPUT_PATH, 'baseline_predictions.csv'), index=False)
print("Baseline predictions saved to:", os.path.join(OUTPUT_PATH, 'baseline_predictions.csv'))

# -------------------------------
# 7. Plot Actual vs Predicted
# -------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(baseline_preds['y_true'], baseline_preds['y_pred_LinearRegression'], alpha=0.3, label='LinearRegression')
plt.scatter(baseline_preds['y_true'], baseline_preds['y_pred_RandomForest'], alpha=0.3, label='RandomForest')
plt.xlabel("Actual totalNumberTransaction")
plt.ylabel("Predicted totalNumberTransaction")
plt.title("Baseline Predictions: Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(PLOT_PATH, 'baseline_actual_vs_predicted.png'), dpi=300)
plt.show()

# -------------------------------
# 8. Plot Residuals
# -------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(baseline_preds['y_true'], baseline_preds['y_true'] - baseline_preds['y_pred_LinearRegression'], alpha=0.3, label='LinearRegression Residuals')
plt.scatter(baseline_preds['y_true'], baseline_preds['y_true'] - baseline_preds['y_pred_RandomForest'], alpha=0.3, label='RandomForest Residuals')
plt.xlabel("Actual totalNumberTransaction")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residuals for Baseline Models")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(PLOT_PATH, 'baseline_residuals.png'), dpi=300)
plt.show()
