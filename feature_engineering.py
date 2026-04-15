"""
feature_engineering.py
=======================
Advanced feature extraction for rotating machinery fault detection.

Two feature families are computed:

A) Time-Domain Statistical Features
   ─────────────────────────────────
   These capture the overall amplitude and shape of the vibration envelope.
   Relevant because bearing faults modulate the signal amplitude (AM effect).

   Feature       | Why it matters
   ─────────────────────────────────────────────────────────────────────
   Mean          | DC offset / gravity component (should be near 0 for vibration)
   Std Dev       | Spread of amplitude — rises with early damage
   RMS           | Energy in signal — gold standard for overall severity
   Peak-to-Peak  | Max excursion — catches sudden impulsive spikes
   Kurtosis      | Impulsiveness — healthy signal ≈ 3; spalled bearing ≈ 10–40
   Skewness      | Asymmetry — healthy signal ≈ 0
   Crest Factor  | Peak / RMS — high values → transient impacts (early fault)

B) Frequency-Domain (FFT) Features
   ──────────────────────────────────
   Bearing fault theory predicts energy at specific frequencies:
     BPFO = Ball Pass Frequency Outer race  (most common first failure)
     BPFI = Ball Pass Frequency Inner race
     BSF  = Ball Spin Frequency
     FTF  = Fundamental Train Frequency

   Rather than hardcoding geometry (which varies per motor), we compute:
   - Spectral energy in frequency bands (0–1kHz, 1–5kHz, 5–10kHz)
   - Spectral peak magnitude and its frequency
   - Spectral entropy (disorder in frequency distribution)
   These are geometry-agnostic and work across motor types.
"""

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import entropy as scipy_entropy
from data_processing import (generate_dataset, N_BEARINGS,
                               SAMPLING_RATE_HZ, _kurtosis, _skewness)


# ─────────────────────────────────────────────────────────────────────────────
# FFT Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────

# Frequency band definitions [Hz] — aligned with typical bearing fault ranges
FREQ_BANDS = {
    "low":   (0,    1_000),   # Shaft/structural modes
    "mid":   (1_000, 5_000),  # Early bearing fault frequencies
    "high":  (5_000, 10_000), # Advanced damage, resonance excitation
}


def fft_features(signal: np.ndarray, fs: int = SAMPLING_RATE_HZ) -> dict:
    """
    Compute frequency-domain features from a single vibration waveform.

    Uses Welch's method (averaged periodogram) instead of raw FFT for
    noise robustness — standard in ISO 13373-3 condition monitoring.

    Parameters
    ----------
    signal : 1-D array of acceleration samples [g]
    fs     : sampling frequency [Hz]

    Returns
    -------
    dict of scalar features
    """
    # Welch PSD: nperseg=1024 gives frequency resolution of fs/1024 ≈ 19.5 Hz
    freqs, psd = welch(signal, fs=fs, nperseg=1024)

    features = {}

    # --- Band energy features ---
    total_power = np.trapezoid(psd, freqs) + 1e-12
    for band_name, (f_lo, f_hi) in FREQ_BANDS.items():
        mask = (freqs >= f_lo) & (freqs < f_hi)
        band_power = np.trapezoid(psd[mask], freqs[mask]) if mask.any() else 0.0
        features[f"fft_band_{band_name}_power"]  = band_power
        features[f"fft_band_{band_name}_ratio"]  = band_power / total_power  # relative energy

    # --- Spectral peak ---
    peak_idx = np.argmax(psd)
    features["fft_peak_freq"]  = float(freqs[peak_idx])   # dominant frequency [Hz]
    features["fft_peak_power"] = float(psd[peak_idx])     # peak PSD value

    # --- Spectral entropy ---
    # Normalize PSD to a probability distribution, then compute entropy.
    # Healthy machine: energy concentrated → low entropy.
    # Faulty machine:  energy spread across bands → high entropy.
    psd_norm = psd / (psd.sum() + 1e-12)
    features["fft_spectral_entropy"] = float(scipy_entropy(psd_norm + 1e-12))

    # --- Spectral centroid --- (frequency weighted by power)
    features["fft_spectral_centroid"] = float(np.sum(freqs * psd) / (np.sum(psd) + 1e-12))

    return features


# ─────────────────────────────────────────────────────────────────────────────
# Full Feature Engineering Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine time-domain + frequency-domain features for all bearings.

    Input  : raw waveform DataFrame (output of generate_dataset)
    Output : flat feature matrix, one row per snapshot

    Feature count per bearing per axis:
        Time-domain:  7 features  (mean, std, rms, p2p, kurt, skew, crest)
        FFT:          10 features (3×band_power, 3×band_ratio, peak_freq,
                                   peak_power, spectral_entropy, centroid)
        Total per axis: 17 features
    4 bearings × 2 axes × 17 + 4 temp = 140 features total
    """
    records = []
    total = len(df)
    # Use first 4096 samples for FFT (sufficient frequency resolution, much faster)
    FFT_WINDOW = 4096

    for idx, row in df.iterrows():
        record = {
            "snapshot_id": row["snapshot_id"],
            "label":       row["label"],
            "rul":         row["rul"],
        }

        for b in range(N_BEARINGS):
            for axis in ["vib_x", "vib_y"]:
                sig    = row[f"bearing_{b}_{axis}"]
                prefix = f"b{b}_{axis}"

                # ── Time-domain ───────────────────────────────────────────
                rms = np.sqrt(np.mean(sig ** 2))
                record[f"{prefix}_mean"]  = float(np.mean(sig))
                record[f"{prefix}_std"]   = float(np.std(sig))
                record[f"{prefix}_rms"]   = float(rms)
                record[f"{prefix}_p2p"]   = float(np.max(sig) - np.min(sig))
                record[f"{prefix}_kurt"]  = float(_kurtosis(sig))
                record[f"{prefix}_skew"]  = float(_skewness(sig))
                record[f"{prefix}_crest"] = float(np.max(np.abs(sig)) / (rms + 1e-10))

                # ── Frequency-domain (windowed for speed) ─────────────────
                fft_feats = fft_features(sig[:FFT_WINDOW], fs=SAMPLING_RATE_HZ)
                for feat_name, feat_val in fft_feats.items():
                    record[f"{prefix}_{feat_name}"] = feat_val

            # Temperature (scalar — no waveform decomposition needed)
            record[f"b{b}_temp"] = float(row[f"bearing_{b}_temp"])

        records.append(record)

        # Progress for long runs
        if (idx + 1) % 200 == 0:
            print(f"[feature_engineering] Processed {idx+1}/{total} snapshots...")

    feature_df = pd.DataFrame(records)
    n_feat = len([c for c in feature_df.columns
                  if c not in ("snapshot_id", "label", "rul")])
    print(f"[feature_engineering] Feature matrix: {feature_df.shape} | {n_feat} features per snapshot")
    return feature_df


# ─────────────────────────────────────────────────────────────────────────────
# Feature Importance Summary (for reporting)
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_EXPLANATIONS = {
    "rms":                    "Root Mean Square — primary severity indicator per ISO 10816",
    "kurt":                   "Kurtosis — detects impulsive bearing spalls (value > 6 = alarm)",
    "crest":                  "Crest Factor — early fault indicator before RMS rises",
    "p2p":                    "Peak-to-Peak — catches sudden amplitude spikes",
    "fft_band_high_ratio":    "High-freq energy ratio — resonance excitation from damage",
    "fft_spectral_entropy":   "Disorder in spectrum — healthy motors have low entropy",
    "fft_spectral_centroid":  "Dominant frequency shift — tracks damage propagation",
    "temp":                   "Temperature — rises due to increased friction from damage",
}

if __name__ == "__main__":
    from data_processing import generate_dataset
    df       = generate_dataset(total_snapshots=50)   # quick test
    feat_df  = build_feature_matrix(df)
    print("\nSample features (last 5 snapshots):")
    cols = ["snapshot_id", "label", "rul",
            "b0_vib_x_rms", "b0_vib_x_kurt", "b2_vib_x_fft_band_high_ratio"]
    print(feat_df[cols].tail())
