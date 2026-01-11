# ATM Network Congestion Prediction and Optimization

A comprehensive machine learning and optimization framework for **forecasting, simulating, and mitigating congestion in ATM networks**.  
This project integrates **classical time-series models, deep learning, and optimization techniques** to support data-driven ATM network planning and control.

---

##  Key Features

-  **Congestion Forecasting**
  - ARIMA, Prophet, SVR
  - LSTM and deep learning models
-  **Feature Engineering & Data Processing**
  - Transaction volume, latency, temporal features
-  **Experimental Evaluation**
  - Baseline comparisons
  - Statistical significance testing
-  **Optimization & Control**
  - Dynamic programming
  - Linear programming formulations
  - Queue control solvers
-  **Simulation Environment**
  - Network-level congestion scenarios
  - Queue dynamics and synthetic data generation
-  **Visualization & Analysis**
  - Latency heatmaps
  - Queue length evolution
  - Prediction vs. actual plots

---

##  Repository Structure

```text
.
├── data/                 # (Ignored) Raw and processed datasets
├── docs/                 # Project documentation & diagrams
├── experiments/          # Experiment configs and profiling
├── models/               # (Ignored) Trained model artifacts
├── notebooks/            # Exploratory and analysis notebooks
├── outputs/              # (Ignored) Metrics, plots, predictions
├── paper/                # LaTeX paper source
├── src/                  # Core source code
│   ├── data_preprocessing
│   ├── modeling
│   │   ├── classical_baselines
│   │   ├── deep_learning
│   │   ├── optimization
│   │   ├── evaluation
│   ├── simulation
│   ├── visualization
│   └── utils
├── requirements.txt
└── LICENSE
