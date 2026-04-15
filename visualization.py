"""
visualization.py
================
Dashboard-style plots for the predictive maintenance system.
Produces a multi-panel figure resembling an industrial condition monitoring HMI.

Panels:
  1. Raw vibration signal (healthy vs fault epoch comparison)
  2. RMS trend over time with fault onset marker
  3. Kurtosis trend (early fault indicator)
  4. Fault probability from classifier vs ground truth
  5. RUL: predicted vs actual over time
  6. Anomaly score trend (Isolation Forest)
  7. Model comparison: Supervised vs Unsupervised (bar chart)
  8. Confusion matrices for both classifiers
  9. Feature importance (top 15 from RF)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from sklearn.metrics import ConfusionMatrixDisplay
import warnings
warnings.filterwarnings("ignore")

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#1a1d27",
    "axes.edgecolor":    "#3a3f5c",
    "axes.labelcolor":   "#c8cde4",
    "xtick.color":       "#8890b5",
    "ytick.color":       "#8890b5",
    "text.color":        "#e0e4f5",
    "grid.color":        "#2a2f45",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "font.size":         9,
})

PALETTE = {
    "healthy":  "#2ecc71",
    "warning":  "#f39c12",
    "fault":    "#e74c3c",
    "rul":      "#3498db",
    "pred":     "#9b59b6",
    "anomaly":  "#e67e22",
    "grid":     "#2a2f45",
    "accent":   "#00d4ff",
}


def _styled_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=10, fontweight="bold",
                 color="#e0e4f5", pad=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_dashboard(raw_df: pd.DataFrame,
                   feature_df: pd.DataFrame,
                   sim_log: pd.DataFrame,
                   clf,
                   anom_model,
                   metrics: dict,
                   output_path: str = "plots/dashboard.png"):
    """
    Main dashboard. All panels in one high-resolution figure.
    """
    fig = plt.figure(figsize=(22, 28), facecolor="#0f1117")
    fig.suptitle("Predictive Maintenance Dashboard — Industrial Motor Health Monitor\n"
                 "Siemens-Inspired Condition Monitoring System",
                 fontsize=16, fontweight="bold", color="#00d4ff", y=0.98)

    gs = gridspec.GridSpec(5, 3, figure=fig,
                           hspace=0.55, wspace=0.38,
                           left=0.07, right=0.97,
                           top=0.95, bottom=0.04)

    n_snap = len(feature_df)
    x_all  = feature_df["snapshot_id"].values
    labels = feature_df["label"].values
    fault_start_idx = int(np.where(labels == 1)[0][0]) if labels.any() else n_snap

    # ── Helper: shade fault region ────────────────────────────────────────
    def shade_fault(ax):
        ax.axvspan(fault_start_idx, n_snap, alpha=0.12,
                   color=PALETTE["fault"], label="Fault Region")
        ax.axvline(fault_start_idx, color=PALETTE["fault"],
                   linestyle="--", linewidth=0.8, alpha=0.7)

    # ─────────────────────────────────────────────────────────────────────
    # Panel 1 — Raw vibration comparison (healthy vs fault window)
    # ─────────────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    healthy_snap = int(fault_start_idx * 0.3)
    fault_snap   = min(fault_start_idx + int(0.1 * (n_snap - fault_start_idx)),
                       n_snap - 1)

    sig_h = raw_df.iloc[healthy_snap]["bearing_0_vib_x"]
    sig_f = raw_df.iloc[fault_snap]["bearing_0_vib_x"]
    t_samples = np.arange(len(sig_h)) / 20_000 * 1000  # ms

    ax1.plot(t_samples[:2000], sig_h[:2000],
             color=PALETTE["healthy"], linewidth=0.7, alpha=0.9,
             label=f"Healthy (T={healthy_snap})")
    ax1.plot(t_samples[:2000], sig_f[:2000] + 1.5,
             color=PALETTE["fault"], linewidth=0.7, alpha=0.9,
             label=f"Fault (T={fault_snap}) — offset +1.5g")
    _styled_ax(ax1, "Vibration Signal Comparison — Bearing 0 (Vib-X)",
               "Time [ms]", "Acceleration [g]")
    ax1.legend(fontsize=8, loc="upper right",
               facecolor="#1a1d27", edgecolor="#3a3f5c")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 2 — RMS trend (all bearings)
    # ─────────────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    bearing_colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]
    for b, bc in enumerate(bearing_colors):
        rms_col = f"b{b}_vib_x_rms"
        if rms_col in feature_df.columns:
            ax2.plot(x_all, feature_df[rms_col],
                     color=bc, linewidth=1.0, alpha=0.85,
                     label=f"Bearing {b}")
    shade_fault(ax2)
    _styled_ax(ax2, "RMS Trend — All Bearings", "Snapshot", "RMS [g]")
    ax2.legend(fontsize=7, facecolor="#1a1d27", edgecolor="#3a3f5c")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 3 — Kurtosis (early fault indicator)
    # ─────────────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    kurt_col = "b2_vib_x_kurt"   # bearing 2 fails first
    if kurt_col in feature_df.columns:
        ax3.plot(x_all, feature_df[kurt_col],
                 color=PALETTE["warning"], linewidth=1.0)
        ax3.axhline(6, color=PALETTE["fault"], linestyle="--",
                    linewidth=0.9, label="Alarm threshold (K=6)")
    shade_fault(ax3)
    _styled_ax(ax3, "Kurtosis — Bearing 2 (Earliest Failure)",
               "Snapshot", "Kurtosis")
    ax3.legend(fontsize=7, facecolor="#1a1d27", edgecolor="#3a3f5c")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 4 — Fault probability from classifier
    # ─────────────────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(sim_log["snapshot_id"], sim_log["fault_prob"],
             color=PALETTE["accent"], linewidth=1.0, label="Fault Probability")
    ax4.fill_between(sim_log["snapshot_id"], sim_log["fault_prob"],
                     alpha=0.2, color=PALETTE["accent"])
    ax4.axhline(0.35, color=PALETTE["warning"], linestyle="--",
                linewidth=0.9, label="Warning threshold")
    ax4.axhline(0.65, color=PALETTE["fault"],   linestyle="--",
                linewidth=0.9, label="Critical threshold")
    shade_fault(ax4)
    _styled_ax(ax4, "Fault Probability — RF Classifier",
               "Snapshot", "P(Fault)")
    ax4.set_ylim(0, 1)
    ax4.legend(fontsize=7, facecolor="#1a1d27", edgecolor="#3a3f5c")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 5 — RUL prediction vs actual
    # ─────────────────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(sim_log["snapshot_id"], sim_log["true_rul"],
             color=PALETTE["healthy"], linewidth=1.2,
             label="Actual RUL", alpha=0.7)
    ax5.plot(sim_log["snapshot_id"], sim_log["rul_pred"],
             color=PALETTE["pred"], linewidth=1.0,
             linestyle="--", label="Predicted RUL")
    ax5.axhline(100, color=PALETTE["fault"], linestyle=":",
                linewidth=0.8, label="Critical threshold")
    _styled_ax(ax5, "Remaining Useful Life — Actual vs Predicted",
               "Snapshot", "RUL [snapshots]")
    ax5.legend(fontsize=7, facecolor="#1a1d27", edgecolor="#3a3f5c")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 6 — Anomaly score
    # ─────────────────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.plot(sim_log["snapshot_id"], sim_log["anomaly_score"],
             color=PALETTE["anomaly"], linewidth=1.0)
    ax6.fill_between(sim_log["snapshot_id"], sim_log["anomaly_score"],
                     alpha=0.2, color=PALETTE["anomaly"])
    shade_fault(ax6)
    _styled_ax(ax6, "Anomaly Score — Isolation Forest",
               "Snapshot", "Anomaly Score [0→1]")
    ax6.set_ylim(0, 1)

    # ─────────────────────────────────────────────────────────────────────
    # Panel 7 — Status timeline
    # ─────────────────────────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 1])
    status_map = {
        "✅  Motor Healthy":              0,
        "⚠️  Warning: Degradation Detected": 1,
        "🔴  Critical: Failure Likely Soon": 2,
    }
    status_numeric = sim_log["status"].map(status_map).fillna(0)
    colors_status  = [PALETTE["healthy"], PALETTE["warning"], PALETTE["fault"]]

    for s_val, s_color in enumerate(colors_status):
        mask = status_numeric == s_val
        if mask.any():
            ax7.fill_between(sim_log["snapshot_id"],
                             status_numeric.where(mask),
                             alpha=0.8, color=s_color,
                             step="post")

    ax7.set_yticks([0, 1, 2])
    ax7.set_yticklabels(["Healthy", "Warning", "Critical"], fontsize=7)
    _styled_ax(ax7, "Alert Status Timeline", "Snapshot", "Status Level")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 8 — Model comparison bar chart
    # ─────────────────────────────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    clf_m  = metrics["classifier"]
    anom_m = metrics["anomaly"]

    metric_names = ["Accuracy", "Precision", "Recall", "F1"]
    clf_vals  = [clf_m["accuracy"], clf_m["precision"],
                 clf_m["recall"],   clf_m["f1"]]
    anom_vals = [anom_m["accuracy"], anom_m["precision"],
                 anom_m["recall"],    anom_m["f1"]]

    x_pos = np.arange(len(metric_names))
    width = 0.35
    ax8.bar(x_pos - width/2, clf_vals,  width, color=PALETTE["accent"],
            alpha=0.8, label="RF Classifier")
    ax8.bar(x_pos + width/2, anom_vals, width, color=PALETTE["anomaly"],
            alpha=0.8, label="Isolation Forest")

    ax8.set_xticks(x_pos)
    ax8.set_xticklabels(metric_names, fontsize=8)
    ax8.set_ylim(0, 1.15)
    ax8.axhline(1.0, color="#3a3f5c", linestyle="--", linewidth=0.6)
    _styled_ax(ax8, "Supervised vs Unsupervised Model Comparison",
               "", "Score")
    ax8.legend(fontsize=7, facecolor="#1a1d27", edgecolor="#3a3f5c")

    # Add value labels on bars
    for bars in [ax8.containers[0], ax8.containers[1]]:
        for rect in bars:
            h = rect.get_height()
            ax8.text(rect.get_x() + rect.get_width() / 2, h + 0.02,
                     f"{h:.2f}", ha="center", va="bottom", fontsize=7,
                     color="#e0e4f5")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 9 & 10 — Confusion matrices
    # ─────────────────────────────────────────────────────────────────────
    ax9  = fig.add_subplot(gs[3, 0])
    ax10 = fig.add_subplot(gs[3, 1])

    for ax_cm, cm, title in [
        (ax9,  clf_m["conf_matrix"],  "Confusion Matrix\nRF Classifier"),
        (ax10, anom_m["conf_matrix"], "Confusion Matrix\nIsolation Forest"),
    ]:
        ax_cm.set_facecolor("#1a1d27")
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=["Normal", "Fault"])
        disp.plot(ax=ax_cm, colorbar=False, cmap="Blues")
        ax_cm.set_title(title, fontsize=9, fontweight="bold",
                        color="#e0e4f5", pad=6)
        ax_cm.tick_params(colors="#8890b5")

    # ─────────────────────────────────────────────────────────────────────
    # Panel 11 — Feature importance
    # ─────────────────────────────────────────────────────────────────────
    ax11 = fig.add_subplot(gs[3, 2])
    try:
        imp = clf.feature_importance().head(15)
        colors_bar = [PALETTE["fault"] if "kurt" in n or "crest" in n
                      else PALETTE["accent"] if "rms" in n or "p2p" in n
                      else PALETTE["rul"]
                      for n in imp.index]
        ax11.barh(range(len(imp)), imp.values, color=colors_bar, alpha=0.85)
        ax11.set_yticks(range(len(imp)))
        ax11.set_yticklabels([n.replace("_", " ")[:20] for n in imp.index],
                             fontsize=7)
        ax11.invert_yaxis()
        _styled_ax(ax11, "Feature Importance — Top 15 (RF)", "Importance", "")
    except Exception as e:
        ax11.text(0.5, 0.5, f"N/A\n{e}", ha="center", va="center",
                  transform=ax11.transAxes)

    # ─────────────────────────────────────────────────────────────────────
    # Panel 12 — Temperature trend
    # ─────────────────────────────────────────────────────────────────────
    ax12 = fig.add_subplot(gs[4, :])
    for b, bc in enumerate(bearing_colors):
        temp_col = f"b{b}_temp"
        if temp_col in feature_df.columns:
            ax12.plot(x_all, feature_df[temp_col],
                      color=bc, linewidth=1.0, alpha=0.9,
                      label=f"Bearing {b}")
    shade_fault(ax12)
    ax12.axhline(40, color=PALETTE["fault"], linestyle="--",
                 linewidth=0.9, label="Thermal alarm (40°C)")
    _styled_ax(ax12, "Temperature Trend — All Bearings [°C]",
               "Snapshot (10-min intervals)", "Temperature [°C]")
    ax12.legend(fontsize=8, loc="upper left",
                facecolor="#1a1d27", edgecolor="#3a3f5c", ncol=5)

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="#0f1117")
    plt.close(fig)
    print(f"[visualization] Dashboard saved → {output_path}")
    return output_path
