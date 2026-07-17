"""
NCW Return Line Pattern Analysis — FBF Project
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — edit these two
# ══════════════════════════════════════════════════════════════════════════════

INPUT_CSV  = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\Data\G5_R21_combined_1min_agg.csv"
OUTPUT_DIR = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\g5r21_Output"

# ══════════════════════════════════════════════════════════════════════════════
# NCW column keywords — any column containing these substrings will be picked up
# ════════════════════
NCW_KEYWORDS = [
    "1ststagemixerNCWreturnlineflow_kgperh_ASide",
    "1ststagemixerNCWreturnlineflow_kgperh_BSide",
    "1ststagemixerNCWreturnlinetemperature_oc_ASide",
    "1ststagemixerNCWreturnlinetemperature_oc_BSide",
    # "SlurrySPMMagFlow",   # 5th NCW-related col
]

# Short display label — SPM checked BEFORE generic flow/temp to avoid collision
def short_label(col: str) -> str:
    c = col.lower()
    if "slurryspm" in c and "aside" in c and "sy" in c:  return "SPM_A_SY"
    if "slurryspm" in c and "aside" in c and "fi" in c:  return "SPM_A_FI"
    if "slurryspm" in c and "bside" in c:                return "SPM_B"
    if "slurryspm" in c:                                  return "SPM"
    if "flow" in c and "aside" in c:                      return "Flow_A"
    if "flow" in c and "bside" in c:                      return "Flow_B"
    if "temp" in c and "aside" in c:                      return "Temp_A"
    if "temp" in c and "bside" in c:                      return "Temp_B"
    return col.split("_")[0][:12]

COL_COLORS = ["#2196F3", "#03A9F4", "#F44336", "#FF7043", "#4CAF50",
              "#9C27B0", "#FF9800", "#795548"]  # up to 8 cols

END_PCT    = 0.15   # last 15% = pre-failure zone
SMOOTH_WIN = 60
ZSCORE_WIN = 300

# ══════════════════════════════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)


def find_ncw_cols(df: pd.DataFrame) -> list:
    """Return all columns that contain any NCW keyword as a substring."""
    found = []
    for col in df.columns:
        for kw in NCW_KEYWORDS:
            if kw.lower() in col.lower():
                found.append(col)
                break
    return found


def compute_signal_score(series: pd.Series) -> dict:
    s = series.dropna().reset_index(drop=True)
    n = len(s)
    if n < 100:
        return None

    split       = int(n * (1 - END_PCT))
    normal_part = s.iloc[:split]
    end_part    = s.iloc[split:]

    mean_normal = normal_part.mean()
    mean_end    = end_part.mean()
    std_normal  = normal_part.std() + 1e-9
    std_end     = end_part.std()
    mean_shift  = abs(mean_end - mean_normal) / std_normal
    std_ratio   = std_end / std_normal

    x = np.arange(len(end_part))
    slope, _, _, p_val, _ = stats.linregress(x, end_part.values)
    norm_slope = abs(slope * len(end_part)) / std_normal

    rolling_mean = s.rolling(ZSCORE_WIN, center=True, min_periods=30).mean()
    rolling_std  = s.rolling(ZSCORE_WIN, center=True, min_periods=30).std().replace(0, 1e-9)
    z_scores     = (s - rolling_mean) / rolling_std
    peak_z_end   = z_scores.iloc[split:].abs().quantile(0.95)

    score = (0.40 * mean_shift + 0.25 * std_ratio +
             0.20 * norm_slope + 0.15 * peak_z_end)

    return {
        "mean_normal":       round(float(mean_normal), 4),
        "mean_end":          round(float(mean_end), 4),
        "mean_shift_sigma":  round(float(mean_shift), 4),
        "std_normal":        round(float(std_normal), 4),
        "std_end":           round(float(std_end), 4),
        "std_ratio":         round(float(std_ratio), 4),
        "norm_slope":        round(float(norm_slope), 4),
        "trend_pval":        round(float(p_val), 6),
        "peak_z_end":        round(float(peak_z_end), 4),
        "composite_score":   round(float(score), 4),
    }


def run():
    print(f"[NCW] Loading: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    # Parse timestamp
    ts_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
    if ts_col:
        df["DateTime"] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.sort_values("DateTime").reset_index(drop=True)

    # Find NCW cols by substring match
    ncw_cols = find_ncw_cols(df)
    if not ncw_cols:
        print("[NCW] ⚠ No NCW columns found. Columns in file:")
        for c in df.columns:
            print(f"       {c}")
        return

    print(f"[NCW] Found {len(ncw_cols)} NCW column(s):")
    for c in ncw_cols:
        print(f"       {c}")

    # Clean each NCW col
    col_series = {}
    for col in ncw_cols:
        s = df[col].copy().ffill().bfill()
        q01, q99 = s.quantile(0.01), s.quantile(0.99)
        col_series[col] = s.clip(q01, q99)

    # Compute scores
    records = []
    for col, series in col_series.items():
        metrics = compute_signal_score(series)
        if metrics is None:
            print(f"[NCW] {col}: too few rows, skipping")
            continue
        short = short_label(col)
        records.append({"column": col, "short": short, "n_rows": len(series.dropna()), **metrics})
        print(f"[NCW] {short:10s}: shift={metrics['mean_shift_sigma']:.3f}s  "
              f"std_ratio={metrics['std_ratio']:.3f}  score={metrics['composite_score']:.4f}")

    if not records:
        print("[NCW] No scoreable columns. Exiting.")
        return

    df_summary = pd.DataFrame(records).sort_values("composite_score", ascending=False)
    best       = df_summary.iloc[0]
    print(f"\n[NCW] >> BEST COLUMN: {best['short']} -- {best['column']}")
    print(f"[NCW]   score={best['composite_score']:.4f}  "
          f"shift={best['mean_shift_sigma']:.3f}s  std_ratio={best['std_ratio']:.3f}")

    # Save summary CSV
    csv_out = os.path.join(OUTPUT_DIR, "ncw_summary.csv")
    df_summary.to_csv(csv_out, index=False)
    print(f"[NCW] Saved summary: {csv_out}")

    # ── PLOT 1: All NCW cols stacked ────────────────────────────────────────
    n = len(ncw_cols)
    fig, axes = plt.subplots(n, 1, figsize=(18, 4 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("NCW Return Line — All Columns (orange = last 15% pre-failure zone)",
                 fontsize=13, fontweight="bold")

    for ax, (col, color) in zip(axes, zip(ncw_cols, COL_COLORS)):
        series = col_series[col].reset_index(drop=True)
        short  = short_label(col)
        nr     = len(series)
        split  = int(nr * (1 - END_PCT))
        smooth = series.rolling(SMOOTH_WIN, center=True, min_periods=10).mean()
        x      = np.arange(nr)

        ax.fill_between(x, series.min(), series.max(), where=(x >= split),
                        alpha=0.15, color="darkorange")
        ax.axvline(split, color="darkorange", linewidth=1.5, linestyle="--", alpha=0.8,
                   label="Pre-failure zone start")
        ax.plot(x, series, color=color, alpha=0.2, linewidth=0.5)
        ax.plot(x, smooth, color=color, linewidth=2.0, label=f"Smoothed (win={SMOOTH_WIN})")

        row = df_summary[df_summary["column"] == col]
        if not row.empty:
            r   = row.iloc[0]
            ann = (f"shift={r['mean_shift_sigma']:.2f}σ  std_ratio={r['std_ratio']:.2f}x  "
                   f"peak_z={r['peak_z_end']:.2f}  ► SCORE={r['composite_score']:.3f}")
            is_best = (col == df_summary.iloc[0]["column"])
            pfx = "★ BEST  " if is_best else "          "
        else:
            ann, pfx = "", ""

        ax.set_title(f"{pfx}{short}   {ann}", fontsize=10)
        ax.set_ylabel(short)
        ax.set_xlabel("Row index")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    plot1 = os.path.join(OUTPUT_DIR, "ncw_all_cols.png")
    fig.savefig(plot1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[NCW] Saved plot: {plot1}")

    # ── PLOT 2: Best column with z-score overlay ─────────────────────────────
    best_col    = df_summary.iloc[0]["column"]
    best_short  = df_summary.iloc[0]["short"]
    best_color  = COL_COLORS[ncw_cols.index(best_col)] if best_col in ncw_cols else COL_COLORS[0]
    series      = col_series[best_col].reset_index(drop=True)
    nr          = len(series)
    split       = int(nr * (1 - END_PCT))
    smooth      = series.rolling(SMOOTH_WIN, center=True, min_periods=10).mean()
    x           = np.arange(nr)

    fig2, ax1 = plt.subplots(figsize=(18, 5), constrained_layout=True)
    ax1.fill_between(x, series.min(), series.max(), where=(x >= split),
                     alpha=0.15, color="darkorange", label="Pre-failure zone")
    ax1.axvline(split, color="darkorange", linewidth=1.5, linestyle="--", alpha=0.8)
    ax1.plot(x, series, color=best_color, alpha=0.2, linewidth=0.5, label="Raw")
    ax1.plot(x, smooth, color=best_color, linewidth=2.0, label=f"Smoothed")
    ax1.set_ylabel(best_short, fontsize=11)
    ax1.set_xlabel("Row index")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    rolling_mean = series.rolling(ZSCORE_WIN, center=True, min_periods=30).mean()
    rolling_std  = series.rolling(ZSCORE_WIN, center=True, min_periods=30).std().replace(0, 1e-9)
    z_scores     = (series - rolling_mean) / rolling_std
    ax2.plot(x, z_scores, color="gray", linewidth=0.8, alpha=0.5, linestyle=":", label="Z-score")
    ax2.axhline(2,  color="gray", linewidth=0.7, linestyle="--", alpha=0.5)
    ax2.axhline(-2, color="gray", linewidth=0.7, linestyle="--", alpha=0.5)
    ax2.set_ylabel("Rolling Z-score", fontsize=9, color="gray")
    ax2.tick_params(axis="y", colors="gray")
    ax2.set_ylim(-6, 6)
    ax2.legend(loc="upper right", fontsize=8)

    r   = df_summary.iloc[0]
    fig2.suptitle(f"★ Best NCW Column: {best_short}\n"
                  f"shift={r['mean_shift_sigma']:.2f}σ  std_ratio={r['std_ratio']:.2f}x  "
                  f"peak_z={r['peak_z_end']:.2f}  score={r['composite_score']:.3f}",
                  fontsize=12, fontweight="bold")

    plot2 = os.path.join(OUTPUT_DIR, "ncw_best_col.png")
    fig2.savefig(plot2, dpi=120, bbox_inches="tight")
    plt.close(fig2)
    print(f"[NCW] Saved plot: {plot2}")

    # ── Text recommendation ──────────────────────────────────────────────────
    lines = [
        "NCW Return Line Pattern Analysis — Recommendation",
        "=" * 60,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Input file: {INPUT_CSV}",
        "",
        "COLUMNS ANALYSED:",
    ]
    for c in ncw_cols:
        lines.append(f"  {c}")
    lines += [
        "",
        "SCORES (highest = strongest pre-failure signal):",
    ]
    for _, row in df_summary.iterrows():
        lines.append(f"  {row['short']:10s}  score={row['composite_score']:.4f}  "
                     f"shift={row['mean_shift_sigma']:.3f}s  std_ratio={row['std_ratio']:.3f}x")
    lines += [
        "",
        f">> BEST COLUMN: {best['short']}",
        f"  Full name : {best['column']}",
        "",
        "NEXT STEPS:",
        "  1. Add best column to FBF feature set",
        "  2. Check how many rows before failure the spike starts",
        "  3. Consider rolling z-score alert (z > 2.5 for N consecutive rows)",
    ]
    rec_path = os.path.join(OUTPUT_DIR, "ncw_recommendation.txt")
    with open(rec_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[NCW] Saved recommendation: {rec_path}")
    print(f"\n[NCW] ✅ Done. All outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()