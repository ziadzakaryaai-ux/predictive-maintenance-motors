"""
data_processing.py
==================
Data generation and preprocessing module for industrial motor predictive maintenance.

Simulates a dataset structurally equivalent to the NASA Bearing Dataset (IMS):
- 4 bearings monitored simultaneously via accelerometers
- Signals: vibration (x-axis, y-axis), temperature
- Sampling rate: 20 kHz, sampled every 10 minutes
- Dataset spans ~100 hours leading up to bearing failure

In production, this module would load raw .csv files from the NASA IMS dataset
(available at: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONSTANTS  (mirror NASA IMS dataset structure)
# ─────────────────────────────────────────────
SAMPLING_RATE_HZ   = 20_000   # 20 kHz accelerometer
SAMPLES_PER_RECORD = 20_480   # ~1 second of data per snapshot
TOTAL_SNAPSHOTS    = 984      # ~164 hours (NASA Run-1 length)
N_BEARINGS         = 4
RANDOM_SEED        = 42


def generate_bearing_signal(snapshot_idx: int,
                             total_snapshots: int,
                             fault_start: int,
                             bearing_id: int,
                             rng: np.random.Generator) -> np.ndarray:
    """
    Generate a synthetic vibration signal that mimics realistic bearing degradation.

    Physics behind the model
    ------------------------
    Stage 0 – Healthy (0 → fault_start):
        Low-amplitude white noise + small sinusoidal component (shaft rotation).

    Stage 1 – Early degradation (fault_start → fault_start + 15% remaining):
        Gradual rise in RMS amplitude. Characteristic fault frequencies (BPFO, BPFI)
        start to appear in the spectrum — still below alarm threshold.

    Stage 2 – Rapid degradation (final 15%):
        Exponential amplitude growth. Impulsive spikes (kurtosis ↑↑).
        Temperature sensor shows correlated rise.

    Parameters
    ----------
    snapshot_idx  : current time step (0-indexed)
    total_snapshots : full run length
    fault_start   : snapshot index when degradation begins
    bearing_id    : 0–3 (each bearing has slightly different fault characteristics)
    rng           : seeded random generator for reproducibility
    """
    n = SAMPLES_PER_RECORD
    t = np.linspace(0, 1, n)

    # --- Shaft rotation frequency and harmonic content ---
    shaft_freq     = 25 + bearing_id * 2          # ~25–31 Hz
    fault_freq     = shaft_freq * (3.5 + bearing_id * 0.3)  # BPFO-like frequency

    # Base healthy signal: shaft rotation + white noise
    signal = (0.05 * np.sin(2 * np.pi * shaft_freq * t) +
              0.02 * np.sin(2 * np.pi * 2 * shaft_freq * t) +
              rng.normal(0, 0.02, n))

    # Degradation progression factor (0 = healthy, 1 = failed)
    if snapshot_idx < fault_start:
        deg = 0.0
    else:
        deg = (snapshot_idx - fault_start) / max(total_snapshots - fault_start, 1)
        deg = np.clip(deg, 0, 1)

    # Exponential fault growth (characteristic of bearing spallation)
    fault_amplitude = 0.1 * np.exp(3.5 * deg)

    # Add fault frequency component with impulsive modulation
    impulse_rate = int(SAMPLING_RATE_HZ / fault_freq)
    impulses = np.zeros(n)
    for k in range(0, n, impulse_rate):
        if k < n:
            width = min(20, n - k)
            impulses[k:k+width] += fault_amplitude * (1 + rng.exponential(0.5))

    # Add narrowband noise around fault frequency (resonance excitation)
    fault_signal = (fault_amplitude * 0.5 * np.sin(2 * np.pi * fault_freq * t) +
                    rng.normal(0, fault_amplitude * 0.3, n) + impulses)

    return signal + fault_signal


def generate_dataset(total_snapshots: int = TOTAL_SNAPSHOTS) -> pd.DataFrame:
    """
    Build the full multi-bearing dataset as a DataFrame.

    Columns
    -------
    snapshot_id   : time step index (0 → total_snapshots-1)
    bearing_{i}_vib_x / _vib_y : vibration in two axes per bearing [g]
    bearing_{i}_temp           : bearing temperature [°C]
    label                      : 0 = Normal, 1 = Fault (any bearing in fault zone)
    rul                        : Remaining Useful Life [snapshots]

    Fault schedule (deterministic per bearing, staggered):
        Bearing 0: fault starts at 75% of run
        Bearing 1: fault starts at 80%
        Bearing 2: fault starts at 70%  ← this one fails earliest
        Bearing 3: fault starts at 85%
    """
    rng = np.random.default_rng(RANDOM_SEED)

    fault_starts = {
        0: int(0.75 * total_snapshots),
        1: int(0.80 * total_snapshots),
        2: int(0.70 * total_snapshots),  # earliest failure
        3: int(0.85 * total_snapshots),
    }

    rows = []
    for snap in range(total_snapshots):
        row = {"snapshot_id": snap}

        for b in range(N_BEARINGS):
            vib_x = generate_bearing_signal(snap, total_snapshots, fault_starts[b], b, rng)
            vib_y = generate_bearing_signal(snap, total_snapshots, fault_starts[b], b+10, rng)

            # Temperature: ambient (25°C) + friction heat, rises with degradation
            deg = max(0, (snap - fault_starts[b])) / max(total_snapshots - fault_starts[b], 1)
            temp = 25 + 15 * np.clip(deg, 0, 1) ** 1.5 + rng.normal(0, 0.3)

            row[f"bearing_{b}_vib_x"] = vib_x
            row[f"bearing_{b}_vib_y"] = vib_y
            row[f"bearing_{b}_temp"]  = temp

        # Label: fault if ANY bearing is in degradation zone (worst-case labelling)
        any_fault = any(snap >= fault_starts[b] for b in range(N_BEARINGS))
        row["label"] = int(any_fault)

        # RUL: snapshots until first bearing failure (bearing 2 is earliest)
        earliest_failure = total_snapshots  # end of run = functional failure
        row["rul"] = max(0, earliest_failure - snap)

        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[data_processing] Dataset created: {len(df)} snapshots × {len(df.columns)} columns")
    return df


def extract_snapshot_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse raw waveform arrays into per-snapshot scalar features.
    This is the statistical feature table fed into ML models.

    For each bearing channel (vib_x, vib_y) we extract:
    - Mean, Std, RMS, Peak-to-Peak, Kurtosis, Skewness, Crest Factor
    Temperature is kept as-is (scalar already).

    Returns a flat DataFrame with one row per snapshot.
    """
    records = []
    for _, row in df.iterrows():
        record = {"snapshot_id": row["snapshot_id"],
                  "label":       row["label"],
                  "rul":         row["rul"]}

        for b in range(N_BEARINGS):
            for axis in ["vib_x", "vib_y"]:
                col = f"bearing_{b}_{axis}"
                sig = row[col]

                mean_val  = np.mean(sig)
                std_val   = np.std(sig)
                rms_val   = np.sqrt(np.mean(sig ** 2))
                p2p_val   = np.ptp(sig)
                kurt_val  = _kurtosis(sig)
                skew_val  = _skewness(sig)
                crest_val = np.max(np.abs(sig)) / (rms_val + 1e-10)

                prefix = f"b{b}_{axis}"
                record[f"{prefix}_mean"]   = mean_val
                record[f"{prefix}_std"]    = std_val
                record[f"{prefix}_rms"]    = rms_val
                record[f"{prefix}_p2p"]    = p2p_val
                record[f"{prefix}_kurt"]   = kurt_val
                record[f"{prefix}_skew"]   = skew_val
                record[f"{prefix}_crest"]  = crest_val

            record[f"b{b}_temp"] = row[f"bearing_{b}_temp"]

        records.append(record)

    stats_df = pd.DataFrame(records)
    print(f"[data_processing] Statistical features shape: {stats_df.shape}")
    return stats_df


# ─────────────────────────────────────────────
# Preprocessing pipeline
# ─────────────────────────────────────────────

def preprocess(stats_df: pd.DataFrame) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Clean and normalize the statistical feature table.

    Steps:
    1. Drop identifier/target columns from feature set
    2. Fill NaN (can arise from near-zero signals → crest factor)
    3. MinMax normalization to [0, 1] (preserves monotonic trends for RUL)
    4. Return scaled DataFrame and fitted scaler (for inference-time use)
    """
    feature_cols = [c for c in stats_df.columns
                    if c not in ("snapshot_id", "label", "rul")]

    X = stats_df[feature_cols].copy()

    # Check and report missing values
    n_missing = X.isnull().sum().sum()
    if n_missing > 0:
        print(f"[data_processing] Found {n_missing} missing values — filling with column median")
        X = X.fillna(X.median())

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X),
                             columns=feature_cols,
                             index=stats_df.index)

    print(f"[data_processing] Preprocessing complete. Feature matrix: {X_scaled.shape}")
    return X_scaled, scaler


# ─────────────────────────────────────────────
# Helper math functions
# ─────────────────────────────────────────────

def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis (Fisher definition). Healthy bearings ≈ 3; faults → 10+"""
    mu, sigma = np.mean(x), np.std(x)
    if sigma < 1e-10:
        return 0.0
    return float(np.mean(((x - mu) / sigma) ** 4) - 3)


def _skewness(x: np.ndarray) -> float:
    mu, sigma = np.mean(x), np.std(x)
    if sigma < 1e-10:
        return 0.0
    return float(np.mean(((x - mu) / sigma) ** 3))


if __name__ == "__main__":
    df      = generate_dataset()
    stats   = extract_snapshot_statistics(df)
    X, scl  = preprocess(stats)
    print(stats[["snapshot_id", "label", "rul", "b0_vib_x_rms", "b2_vib_x_kurt"]].tail(10))
