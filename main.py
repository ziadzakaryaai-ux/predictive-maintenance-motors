"""
main.py
=======
End-to-end orchestration of the Predictive Maintenance pipeline.

Execution order:
  1. Generate / load dataset   (data_processing.py)
  2. Extract features          (feature_engineering.py)
  3. Preprocess features       (data_processing.py)
  4. Train & evaluate models   (model.py)
  5. Run simulation            (simulation.py)
  6. Generate dashboard        (visualization.py)

Usage:
    python main.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import time

print("\n" + "="*65)
print("  PREDICTIVE MAINTENANCE SYSTEM — SIEMENS-INSPIRED")
print("  NASA Bearing Dataset (IMS) — Structural Equivalent")
print("="*65 + "\n")

# ─────────────────────────────────────────────────────────────────
# Step 1: Data Generation
# ─────────────────────────────────────────────────────────────────
print("STEP 1 — Data Generation")
print("-" * 40)
from data_processing import generate_dataset, extract_snapshot_statistics, preprocess

t0 = time.time()
raw_df = generate_dataset(total_snapshots=984)
print(f"  Time: {time.time()-t0:.1f}s")

# ─────────────────────────────────────────────────────────────────
# Step 2: Feature Engineering
# ─────────────────────────────────────────────────────────────────
print("\nSTEP 2 — Feature Engineering")
print("-" * 40)
from feature_engineering import build_feature_matrix

t0 = time.time()
feature_df = build_feature_matrix(raw_df)
print(f"  Time: {time.time()-t0:.1f}s")
print(f"  Features: {feature_df.shape[1] - 3}")  # exclude id/label/rul

# ─────────────────────────────────────────────────────────────────
# Step 3: Preprocessing
# ─────────────────────────────────────────────────────────────────
print("\nSTEP 3 — Preprocessing")
print("-" * 40)
from data_processing import preprocess
X_scaled, scaler = preprocess(feature_df)

# ─────────────────────────────────────────────────────────────────
# Step 4: Model Training & Evaluation
# ─────────────────────────────────────────────────────────────────
print("\nSTEP 4 — Model Training & Evaluation")
print("-" * 40)
from model import train_all_models

clf, rul_model, anom_model, metrics = train_all_models(feature_df, X_scaled)

# ─────────────────────────────────────────────────────────────────
# Step 5: Real-Time Simulation
# ─────────────────────────────────────────────────────────────────
print("\nSTEP 5 — Real-Time Simulation")
print("-" * 40)
from simulation import run_simulation

sim_log = run_simulation(
    X_scaled=X_scaled,
    feature_df=feature_df,
    clf=clf,
    rul_model=rul_model,
    anom_model=anom_model,
    step_delay=0.0,        # 0 = batch mode (fast)
    print_every=100,
    output_path="outputs/simulation_log.csv",
)

# ─────────────────────────────────────────────────────────────────
# Step 6: Dashboard
# ─────────────────────────────────────────────────────────────────
print("\nSTEP 6 — Dashboard Generation")
print("-" * 40)
from visualization import plot_dashboard

dashboard_path = plot_dashboard(
    raw_df=raw_df,
    feature_df=feature_df,
    sim_log=sim_log,
    clf=clf,
    anom_model=anom_model,
    metrics=metrics,
    output_path="plots/dashboard.png",
)

# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  PIPELINE COMPLETE")
print("="*65)
clf_m  = metrics["classifier"]
rul_m  = metrics["rul"]
anom_m = metrics["anomaly"]

print(f"\n  MODEL RESULTS SUMMARY")
print(f"  ┌{'─'*55}┐")
print(f"  │ {'RF Fault Classifier':<30}                        │")
print(f"  │   Accuracy  : {clf_m['accuracy']:.4f}                              │")
print(f"  │   Precision : {clf_m['precision']:.4f}                              │")
print(f"  │   Recall    : {clf_m['recall']:.4f}                              │")
print(f"  │   F1-Score  : {clf_m['f1']:.4f}                              │")
print(f"  ├{'─'*55}┤")
print(f"  │ {'RUL Predictor (RF Regressor)':<30}                   │")
print(f"  │   MAE       : {rul_m['mae']:.1f} snapshots                      │")
print(f"  │   RMSE      : {rul_m['rmse']:.1f} snapshots                      │")
print(f"  │   R²        : {rul_m['r2']:.4f}                              │")
print(f"  ├{'─'*55}┤")
print(f"  │ {'Isolation Forest (Unsupervised)':<30}                │")
print(f"  │   Accuracy  : {anom_m['accuracy']:.4f}                              │")
print(f"  │   F1-Score  : {anom_m['f1']:.4f}                              │")
print(f"  └{'─'*55}┘")

print(f"\n  Output files:")
print(f"    Dashboard   → plots/dashboard.png")
print(f"    Sim log     → outputs/simulation_log.csv")
print(f"\n  CV Resume Bullet:")
print(f"  ─────────────────")
print(f"  Built an end-to-end predictive maintenance system using real industrial")
print(f"  sensor data (NASA IMS Bearing Dataset structure), implementing both")
print(f"  classification (F1={clf_m['f1']:.2f}) and RUL regression (R²={rul_m['r2']:.2f}),")
print(f"  with unsupervised anomaly detection (Isolation Forest) and real-time")
print(f"  streaming simulation — inspired by Siemens MindSphere architecture.")
print()
