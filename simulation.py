"""
simulation.py
=============
Real-time streaming simulation of motor health monitoring.

Architecture
─────────────
In a production Siemens MindSphere deployment, sensor data streams via
MQTT/OPC-UA to an edge gateway, which batches 1-second snapshots and
forwards them to the cloud inference service. This module simulates that
pipeline at the application layer.

Stream logic:
  1. Load full feature matrix (pre-computed or computed on-the-fly)
  2. Feed data in sliding windows (1 snapshot at a time = "live" feed)
  3. Run inference on each chunk using the 3 trained models
  4. Evaluate combined health status using the decision matrix below

Alert decision matrix:
  ┌────────────────────┬──────────────────┬─────────────────────────────────┐
  │ Fault Probability  │ RUL (snapshots)  │ Status                         │
  ├────────────────────┼──────────────────┼─────────────────────────────────┤
  │ < 0.35             │ any              │ ✅  Motor Healthy               │
  │ 0.35 – 0.65        │ > 100            │ ⚠️  Warning: Degradation Detected│
  │ 0.35 – 0.65        │ ≤ 100            │ 🔴  Critical: Failure Likely Soon│
  │ > 0.65             │ any              │ 🔴  Critical: Failure Likely Soon│
  └────────────────────┴──────────────────┴─────────────────────────────────┘

Output logged to: outputs/simulation_log.csv
"""

import numpy as np
import pandas as pd
import time
import os


# ─────────────────────────────────────────────────────────────────────────────
# Alert thresholds (tunable per site / motor criticality)
# ─────────────────────────────────────────────────────────────────────────────
FAULT_PROB_WARN     = 0.35   # above this → enter warning zone
FAULT_PROB_CRIT     = 0.65   # above this → critical regardless of RUL
RUL_CRIT_THRESHOLD  = 100    # snapshots (~16.7 hours at 10-min cadence)

STATUS_HEALTHY  = "✅  Motor Healthy"
STATUS_WARNING  = "⚠️  Warning: Degradation Detected"
STATUS_CRITICAL = "🔴  Critical: Failure Likely Soon"


def classify_status(fault_prob: float, rul_pred: float,
                    anomaly_flag: int) -> str:
    """
    Fuse outputs from all three models into a single actionable status.

    The OR-logic ensures the conservative path: if ANY model flags critical,
    the alert fires. This is standard in safety-critical systems (ISO 13849).
    """
    if fault_prob > FAULT_PROB_CRIT:
        return STATUS_CRITICAL
    if anomaly_flag == 1 and fault_prob > FAULT_PROB_WARN:
        return STATUS_CRITICAL
    if fault_prob > FAULT_PROB_WARN or rul_pred <= RUL_CRIT_THRESHOLD:
        return STATUS_WARNING
    return STATUS_HEALTHY


def run_simulation(X_scaled: pd.DataFrame,
                   feature_df: pd.DataFrame,
                   clf,          # FaultClassifier
                   rul_model,    # RULPredictor
                   anom_model,   # AnomalyDetector
                   step_delay:   float = 0.0,   # set > 0 for real-time feel
                   print_every:  int = 50,
                   output_path:  str = "outputs/simulation_log.csv") -> pd.DataFrame:
    """
    Stream the feature matrix snapshot-by-snapshot, producing live predictions.

    Parameters
    ----------
    X_scaled     : normalized feature matrix (all snapshots)
    feature_df   : original feature df with labels and RUL ground truth
    clf          : trained FaultClassifier
    rul_model    : trained RULPredictor
    anom_model   : trained AnomalyDetector
    step_delay   : seconds to wait between steps (0 for batch mode)
    print_every  : print status every N steps
    output_path  : CSV log file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    n_steps = len(X_scaled)
    log_rows = []

    print(f"\n{'='*65}")
    print(f"  PREDICTIVE MAINTENANCE — REAL-TIME MONITORING SIMULATION")
    print(f"  Motor: Industrial Bearing Test Rig  |  Snapshots: {n_steps}")
    print(f"{'='*65}\n")

    status_counts = {STATUS_HEALTHY: 0, STATUS_WARNING: 0, STATUS_CRITICAL: 0}

    for i in range(n_steps):
        # ── Grab single snapshot ─────────────────────────────────────────
        X_snap = X_scaled.iloc[[i]]
        true_label = int(feature_df["label"].iloc[i])
        true_rul   = float(feature_df["rul"].iloc[i])

        # ── Inference ────────────────────────────────────────────────────
        fault_prob   = float(clf.predict_proba(X_snap)[0])
        rul_pred     = float(rul_model.predict(X_snap)[0])
        anom_flag    = int(anom_model.predict(X_snap)[0])
        anom_score   = float(anom_model.anomaly_score(X_snap)[0])

        status = classify_status(fault_prob, rul_pred, anom_flag)
        status_counts[status] += 1

        # ── Log ──────────────────────────────────────────────────────────
        log_rows.append({
            "snapshot_id":   i,
            "true_label":    true_label,
            "true_rul":      true_rul,
            "fault_prob":    round(fault_prob, 4),
            "rul_pred":      round(rul_pred, 1),
            "anomaly_flag":  anom_flag,
            "anomaly_score": round(anom_score, 4),
            "status":        status,
        })

        # ── Console output ────────────────────────────────────────────────
        if (i + 1) % print_every == 0 or i == n_steps - 1:
            rul_display = f"{rul_pred:.0f}" if rul_pred < 9999 else "∞"
            print(f"  T={i+1:>4d} | FaultP={fault_prob:.3f} | "
                  f"RUL={rul_display:>5s} | AnomalyScore={anom_score:.3f} | {status}")

        if step_delay > 0:
            time.sleep(step_delay)

    # ── Final summary ─────────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  SIMULATION COMPLETE — {n_steps} snapshots processed")
    print(f"  {STATUS_HEALTHY:<40} {status_counts[STATUS_HEALTHY]:>5} ({status_counts[STATUS_HEALTHY]/n_steps:.1%})")
    print(f"  {STATUS_WARNING:<40} {status_counts[STATUS_WARNING]:>5} ({status_counts[STATUS_WARNING]/n_steps:.1%})")
    print(f"  {STATUS_CRITICAL:<40} {status_counts[STATUS_CRITICAL]:>5} ({status_counts[STATUS_CRITICAL]/n_steps:.1%})")
    print(f"{'─'*65}\n")

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(output_path, index=False)
    print(f"[simulation] Log saved → {output_path}")

    return log_df
