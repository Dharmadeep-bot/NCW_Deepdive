
import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from datetime import datetime
from itertools import product

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

F_DIR      = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\NF_vs_F\F_Datasets"
NF_DIR     = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\NF_vs_F\NF_Datasets"
OUTPUT_DIR = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\NF_vs_F\Output_WithinGasifier"

SENSOR_KEYWORDS = [
    "SlurryPDI",
    "OxygenPDI",
    "SlurrySPMMagFlow",
    "1ststagetemperature",
    "Slurrypressure",
    "OxygenFlowtoMixers",
    "OxygenControlvalveSPPV",
]

EXCLUDE_KEYWORDS = ["minus", " - ", "_minus_"]

END_PCT    = 0.15
SMOOTH_WIN = 60
ALPHA      = 0.05

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
#  COLUMN HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def is_excluded(col: str) -> bool:
    return any(kw.lower() in col.lower() for kw in EXCLUDE_KEYWORDS)


def find_sensor_cols(df: pd.DataFrame) -> dict:
    """Returns {keyword: matched_col_name}. One match per keyword, minus cols excluded."""
    result = {}
    for kw in SENSOR_KEYWORDS:
        for col in df.columns:
            if kw.lower() in col.lower() and not is_excluded(col):
                result[kw] = col
                break
    return result


def short_name(kw: str) -> str:
    return {
        "SlurryPDI":              "SlurryPDI",
        "OxygenPDI":              "OxygenPDI",
        "SlurrySPMMagFlow":       "SlurryFlow",
        "1ststagetemperature":    "Temperature",
        "Slurrypressure":         "SlurryPressure",
        "OxygenFlowtoMixers":     "OxygenFlow",
        "OxygenControlvalveSPPV": "OxygenSetpoint",
    }.get(kw, kw[:16])

# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts_col = next(
        (c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None
    )
    if ts_col:
        df["_ts"] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.sort_values("_ts").reset_index(drop=True)
    return df


def get_gasifier_csv_map(root_dir: str) -> dict:
    """
    Scans root_dir for subfolders (G1, G4, G5 etc.) and returns:
      { "G1": [path1, path2], "G4": [path3], ... }
    Also handles flat layout (no subfolders) by treating all files as one group.
    """
    result = {}
    # Check for subfolders first
    subfolders = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]
    if subfolders:
        for sf in sorted(subfolders):
            csvs = sorted(glob.glob(os.path.join(root_dir, sf, "*.csv")))
            if csvs:
                result[sf.upper()] = csvs
    else:
        # Flat layout — group by gasifier prefix in filename (G1, G4, G5 etc.)
        all_csvs = sorted(glob.glob(os.path.join(root_dir, "*.csv")))
        for path in all_csvs:
            fname = os.path.basename(path).upper()
            # Extract gasifier ID e.g. G1, G4, G5 from filename start
            gid = None
            for prefix in ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"]:
                if fname.startswith(prefix):
                    gid = prefix
                    break
            if gid:
                result.setdefault(gid, []).append(path)

    return result

# ══════════════════════════════════════════════════════════════════════════════
#  STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

def ks_test(s1: pd.Series, s2: pd.Series) -> dict:
    a, b = s1.dropna().values, s2.dropna().values
    if len(a) < 20 or len(b) < 20:
        return {"ks_stat": np.nan, "ks_pval": np.nan, "significant": False}
    stat, pval = stats.ks_2samp(a, b)
    return {
        "ks_stat":     round(float(stat), 4),
        "ks_pval":     round(float(pval), 6),
        "significant": bool(pval < ALPHA),
    }


def compute_comparison(f_s: pd.Series, nf_s: pd.Series) -> dict:
    f  = f_s.dropna().reset_index(drop=True)
    nf = nf_s.dropna().reset_index(drop=True)

    f_mean,  f_std  = f.mean(),  f.std()  + 1e-9
    nf_mean, nf_std = nf.mean(), nf.std() + 1e-9
    pooled_std = (f_std + nf_std) / 2
    mean_shift = abs(f_mean - nf_mean) / pooled_std

    f_end  = f.iloc[int(len(f)  * (1 - END_PCT)):]
    nf_end = nf.iloc[int(len(nf) * (1 - END_PCT)):]
    end_shift = abs(f_end.mean() - nf_end.mean()) / pooled_std

    ks_bulk = ks_test(f, nf)
    ks_end  = ks_test(pd.Series(f_end.values), pd.Series(nf_end.values))

    return {
        "f_mean":                 round(float(f_mean), 4),
        "nf_mean":                round(float(nf_mean), 4),
        "f_std":                  round(float(f_std), 4),
        "nf_std":                 round(float(nf_std), 4),
        "mean_shift_sigma":       round(float(mean_shift), 4),
        "end_window_shift_sigma": round(float(end_shift), 4),
        "end_amplifies":          bool(end_shift > mean_shift),
        **{f"bulk_{k}": v for k, v in ks_bulk.items()},
        **{f"end_{k}":  v for k, v in ks_end.items()},
    }


def verdict(d: dict) -> str:
    sig   = d["bulk_significant"]
    shift = d["mean_shift_sigma"]
    amp   = d["end_amplifies"]
    if sig and shift > 1.0 and amp:  return "✅ STRONG SIGNAL"
    if sig and shift > 0.5:          return "⚠  WEAK SIGNAL"
    if sig:                           return "〰  MARGINAL"
    return "❌ NO SIGNAL"

# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_timelines(df_f, df_nf, col_pairs, df_stats, pair_label, f_rows, nf_rows):
    n = len(col_pairs)
    fig, axes = plt.subplots(n, 1, figsize=(20, 4 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"{pair_label}  [WITHIN-GASIFIER]\n"
        f"Failure (red, {f_rows:,} rows) vs Non-Failure (blue, {nf_rows:,} rows)",
        fontsize=13, fontweight="bold",
    )

    for ax, (kw, fc, nfc) in zip(axes, col_pairs):
        f_s  = df_f[fc].copy().ffill().bfill()
        nf_s = df_nf[nfc].copy().ffill().bfill()
        for s in [f_s, nf_s]:
            q1, q99 = s.quantile(0.01), s.quantile(0.99)
            s.clip(q1, q99, inplace=True)
        f_s  = f_s.reset_index(drop=True)
        nf_s = nf_s.reset_index(drop=True)

        f_sm  = f_s.rolling(SMOOTH_WIN, center=True, min_periods=10).mean()
        nf_sm = nf_s.rolling(SMOOTH_WIN, center=True, min_periods=10).mean()
        split = int(len(f_s) * (1 - END_PCT))

        ax.plot(np.arange(len(f_s)),  f_s,   color="#F44336", alpha=0.12, linewidth=0.5)
        ax.plot(np.arange(len(f_s)),  f_sm,  color="#F44336", linewidth=2.0, label="Failure")
        ax.plot(np.arange(len(nf_s)), nf_s,  color="#2196F3", alpha=0.12, linewidth=0.5)
        ax.plot(np.arange(len(nf_s)), nf_sm, color="#2196F3", linewidth=2.0, label="Non-Failure")
        ax.axvspan(split, len(f_s), alpha=0.10, color="red",
                   label=f"Failure last {int(END_PCT*100)}%")
        ax.axvline(split, color="red", linewidth=1.2, linestyle="--", alpha=0.6)

        row = df_stats[df_stats["keyword"] == kw]
        ann = ""
        if not row.empty:
            r   = row.iloc[0]
            ann = (f"shift={r['mean_shift_sigma']:.2f}σ  "
                   f"end_shift={r['end_window_shift_sigma']:.2f}σ  "
                   f"KS_p={r['bulk_ks_pval']:.4f}  {r['verdict']}")

        sn = short_name(kw)
        ax.set_title(f"{sn}   {ann}", fontsize=10)
        ax.set_ylabel(sn, fontsize=9)
        ax.set_xlabel("Row index", fontsize=8)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    return fig


def plot_histograms(df_f, df_nf, col_pairs, df_stats, pair_label):
    n = len(col_pairs)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(7 * ncols, 4.5 * nrows),
                              constrained_layout=True)
    axes_flat = np.array(axes).flatten()
    fig.suptitle(f"{pair_label} — Distribution Comparison [WITHIN-GASIFIER]",
                 fontsize=12, fontweight="bold")

    for ax, (kw, fc, nfc) in zip(axes_flat, col_pairs):
        f_s  = df_f[fc].copy().ffill().bfill()
        nf_s = df_nf[nfc].copy().ffill().bfill()
        for s in [f_s, nf_s]:
            q1, q99 = s.quantile(0.01), s.quantile(0.99)
            s.clip(q1, q99, inplace=True)

        row      = df_stats[df_stats["keyword"] == kw]
        verd_txt = row.iloc[0]["verdict"]      if not row.empty else ""
        ks_p     = row.iloc[0]["bulk_ks_pval"] if not row.empty else np.nan
        sn       = short_name(kw)

        ax.hist(f_s.dropna(),  bins=60, alpha=0.5, color="#F44336",
                density=True, label="Failure")
        ax.hist(nf_s.dropna(), bins=60, alpha=0.5, color="#2196F3",
                density=True, label="Non-Failure")

        f_end = f_s.iloc[int(len(f_s) * (1 - END_PCT)):]
        ax.hist(f_end.dropna(), bins=30, alpha=0.5, color="darkred",
                density=True, histtype="step", linewidth=2.0,
                label=f"Failure last {int(END_PCT*100)}%")

        ax.set_title(f"{sn}\nKS p={ks_p:.4f}   {verd_txt}", fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlabel("Value", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.grid(True, alpha=0.3)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    return fig

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run():
    f_map  = get_gasifier_csv_map(F_DIR)
    nf_map = get_gasifier_csv_map(NF_DIR)

    if not f_map:
        print(f"[FvNF] ⚠ No CSVs found under F_DIR: {F_DIR}")
        return
    if not nf_map:
        print(f"[FvNF] ⚠ No CSVs found under NF_DIR: {NF_DIR}")
        return

    # Only gasifiers present in BOTH F and NF
    common_gasifiers = sorted(set(f_map.keys()) & set(nf_map.keys()))
    if not common_gasifiers:
        print(f"[FvNF] ⚠ No common gasifier subfolders found.")
        print(f"        F  folders: {list(f_map.keys())}")
        print(f"        NF folders: {list(nf_map.keys())}")
        return

    print(f"[FvNF] Gasifiers with both F and NF data: {common_gasifiers}\n")
    for g in common_gasifiers:
        print(f"  {g}  →  F: {[os.path.basename(p) for p in f_map[g]]}"
              f"   NF: {[os.path.basename(p) for p in nf_map[g]]}")
    print()

    all_stats          = []
    gasifier_verdicts  = {}   # {gasifier: agg_df}

    for gasifier in common_gasifiers:
        f_paths  = f_map[gasifier]
        nf_paths = nf_map[gasifier]

        # Subfolder for this gasifier's outputs
        g_out = os.path.join(OUTPUT_DIR, gasifier)
        os.makedirs(g_out, exist_ok=True)

        print(f"[FvNF] ══════════════════════════════════════")
        print(f"[FvNF]  GASIFIER {gasifier}")
        print(f"[FvNF]  {len(f_paths)} failure run(s) × {len(nf_paths)} non-failure run(s)"
              f" = {len(f_paths)*len(nf_paths)} pair(s)")
        print(f"[FvNF] ══════════════════════════════════════")

        g_stats = []

        for f_path, nf_path in product(f_paths, nf_paths):
            f_name  = os.path.splitext(os.path.basename(f_path))[0]
            nf_name = os.path.splitext(os.path.basename(nf_path))[0]
            pair_label = f"{f_name}  vs  {nf_name}"
            print(f"\n[FvNF]  ── {pair_label} ──")

            df_f  = load_csv(f_path)
            df_nf = load_csv(nf_path)
            print(f"[FvNF]     Failure rows: {len(df_f):,}   Non-failure rows: {len(df_nf):,}")

            f_kw_map  = find_sensor_cols(df_f)
            nf_kw_map = find_sensor_cols(df_nf)

            if not f_kw_map:
                print(f"[FvNF]     ⚠ No sensor keywords matched in FAILURE file.")
                continue
            if not nf_kw_map:
                print(f"[FvNF]     ⚠ No sensor keywords matched in NON-FAILURE file.")
                continue

            common_kws = [kw for kw in f_kw_map if kw in nf_kw_map]
            if not common_kws:
                print(f"[FvNF]     ⚠ No common sensor keywords between the two files.")
                continue

            col_pairs = [(kw, f_kw_map[kw], nf_kw_map[kw]) for kw in common_kws]

            # ── Stats ─────────────────────────────────────────────────────────
            pair_stats = []
            for kw, fc, nfc in col_pairs:
                f_s  = df_f[fc].copy().ffill().bfill()
                nf_s = df_nf[nfc].copy().ffill().bfill()
                for s in [f_s, nf_s]:
                    q1, q99 = s.quantile(0.01), s.quantile(0.99)
                    s.clip(q1, q99, inplace=True)

                comp = compute_comparison(f_s, nf_s)
                verd = verdict(comp)
                sn   = short_name(kw)

                row = {
                    "gasifier": gasifier,
                    "f_file":   f_name,
                    "nf_file":  nf_name,
                    "keyword":  kw,
                    "sensor":   sn,
                    "verdict":  verd,
                    **comp,
                }
                pair_stats.append(row)
                g_stats.append(row)
                all_stats.append(row)

                print(f"[FvNF]     {sn:16s}: shift={comp['mean_shift_sigma']:.2f}σ  "
                      f"end_shift={comp['end_window_shift_sigma']:.2f}σ  "
                      f"KS_p={comp['bulk_ks_pval']:.4f}  {verd}")

            df_pair = pd.DataFrame(pair_stats)
            safe    = f"{f_name}_vs_{nf_name}"

            # Save stats CSV
            df_pair.to_csv(os.path.join(g_out, f"{safe}_stats.csv"), index=False)

            # Timeline plot
            fig_tl = plot_timelines(df_f, df_nf, col_pairs, df_pair,
                                    pair_label, len(df_f), len(df_nf))
            fig_tl.savefig(os.path.join(g_out, f"{safe}_timeline.png"),
                           dpi=110, bbox_inches="tight")
            plt.close(fig_tl)

            # Histogram plot
            fig_hs = plot_histograms(df_f, df_nf, col_pairs, df_pair, pair_label)
            fig_hs.savefig(os.path.join(g_out, f"{safe}_histograms.png"),
                           dpi=110, bbox_inches="tight")
            plt.close(fig_hs)

            print(f"[FvNF]     Saved: {safe}_timeline.png + _histograms.png + _stats.csv")

        # ── Per-gasifier summary ───────────────────────────────────────────────
        if not g_stats:
            continue

        df_g = pd.DataFrame(g_stats)
        n_pairs = df_g.groupby("sensor")["bulk_significant"].count()

        agg = (
            df_g.groupby("sensor")
            .agg(
                n_pairs       =("bulk_significant", "count"),
                n_significant =("bulk_significant", "sum"),
                avg_shift     =("mean_shift_sigma", "mean"),
                avg_end_shift =("end_window_shift_sigma", "mean"),
                avg_ks_pval   =("bulk_ks_pval", "mean"),
            )
            .reset_index()
            .sort_values("avg_shift", ascending=False)
        )

        def g_verdict(row):
            if row["n_significant"] == row["n_pairs"] and row["avg_shift"] > 1.0:
                return "✅ STRONG"
            elif row["n_significant"] >= row["n_pairs"] / 2 and row["avg_shift"] > 0.5:
                return "⚠  WEAK"
            elif row["n_significant"] > 0:
                return "〰  MARGINAL"
            return "❌ NONE"

        agg["verdict"] = agg.apply(g_verdict, axis=1)
        gasifier_verdicts[gasifier] = agg

        g_lines = [
            f"Gasifier {gasifier} — Within-Gasifier F vs NF Summary",
            "=" * 60,
            f"F runs : {[os.path.basename(p) for p in f_paths]}",
            f"NF runs: {[os.path.basename(p) for p in nf_paths]}",
            f"Total pairs: {len(f_paths) * len(nf_paths)}",
            "",
            f"{'Sensor':<18} {'Sig/Pairs':>10} {'Avg shift':>10} {'Avg end shift':>14}   Verdict",
            "-" * 65,
        ]
        for _, r in agg.iterrows():
            g_lines.append(
                f"{r['sensor']:<18} {int(r['n_significant'])}/{int(r['n_pairs']):>8}"
                f"  {r['avg_shift']:>9.3f}σ  {r['avg_end_shift']:>13.3f}σ   {r['verdict']}"
            )

        g_text = "\n".join(g_lines)
        with open(os.path.join(g_out, f"{gasifier}_summary.txt"), "w", encoding="utf-8") as f:
            f.write(g_text)
        print(f"\n[FvNF]  {gasifier} Summary:\n{g_text}\n")

    # ── FINAL VERDICT across all gasifiers ────────────────────────────────────
    if not all_stats:
        print("[FvNF] No stats computed.")
        return

    df_all = pd.DataFrame(all_stats)
    df_all.to_csv(os.path.join(OUTPUT_DIR, "all_pairs_stats.csv"), index=False)

    final_agg = (
        df_all.groupby("sensor")
        .agg(
            n_pairs       =("bulk_significant", "count"),
            n_significant =("bulk_significant", "sum"),
            avg_shift     =("mean_shift_sigma", "mean"),
            avg_end_shift =("end_window_shift_sigma", "mean"),
            avg_ks_pval   =("bulk_ks_pval", "mean"),
        )
        .reset_index()
        .sort_values("avg_shift", ascending=False)
    )

    def final_verdict(row):
        ratio = row["n_significant"] / row["n_pairs"] if row["n_pairs"] > 0 else 0
        if ratio == 1.0 and row["avg_shift"] > 1.0:
            return "✅ CONSISTENT SIGNAL"
        elif ratio >= 0.5 and row["avg_shift"] > 0.5:
            return "⚠  PARTIAL SIGNAL"
        elif ratio > 0:
            return "〰  MARGINAL"
        return "❌ NO SIGNAL"

    final_agg["verdict"] = final_agg.apply(final_verdict, axis=1)
    any_strong = (final_agg["verdict"] == "✅ CONSISTENT SIGNAL").any()
    any_signal = final_agg["verdict"].str.contains("SIGNAL|MARGINAL").any()

    lines = [
        "FINAL VERDICT — Within-Gasifier F vs NF Comparison",
        "=" * 65,
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Gasifiers : {common_gasifiers}",
        f"Total pairs: {len(df_all) // len(SENSOR_KEYWORDS) if len(SENSOR_KEYWORDS) else len(df_all)}",
        "",
        "NOTE: This is within-gasifier only — operating range differences",
        "      between gasifiers are eliminated. Signals here are real.",
        "",
        f"{'Sensor':<18} {'Sig/Pairs':>10} {'Avg shift':>10} {'Avg end shift':>14} {'Avg KS_p':>10}   Verdict",
        "-" * 85,
    ]

    for _, r in final_agg.iterrows():
        lines.append(
            f"{r['sensor']:<18} {int(r['n_significant'])}/{int(r['n_pairs']):>8}"
            f"  {r['avg_shift']:>9.3f}σ  {r['avg_end_shift']:>13.3f}σ"
            f"  {r['avg_ks_pval']:>9.4f}   {r['verdict']}"
        )

    lines += ["", "═" * 65, "CONCLUSION:", "═" * 65]
    if any_strong:
        lines += [
            "✅ REAL FAILURE SIGNATURES EXIST in the within-gasifier comparison.",
            "   These patterns are NOT just operating-range differences between",
            "   gasifiers — they are genuine failure vs normal behaviour.",
            "",
            "   Sensors with CONSISTENT SIGNAL are strong candidates to:",
            "   → Add to FBF feature set",
            "   → Use as early warning indicators",
            "   → Present to Reliance as validated failure signals",
        ]
    elif any_signal:
        lines += [
            "⚠  WEAK/PARTIAL signals found within-gasifier.",
            "   Some sensors show differences but not strongly or consistently.",
            "   → Try increasing END_PCT to 0.25 to widen the failure window",
            "   → The failure signature may be very late-stage only",
            "   → Ask Reliance to confirm CSV ends AT the failure event",
        ]
    else:
        lines += [
            "❌ NO CLEAR SIGNAL within-gasifier.",
            "   Failure and non-failure runs of the SAME gasifier look identical.",
            "   This strongly suggests the data does NOT include actual failure",
            "   signatures — likely truncated before the failure event.",
            "   → Ask Reliance: does the failure CSV end AT/AFTER failure?",
            "   → Request data with confirmed failure timestamps",
        ]

    text = "\n".join(lines)
    with open(os.path.join(OUTPUT_DIR, "FINAL_VERDICT.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    print("\n" + "=" * 65)
    print(text)
    print(f"\n[FvNF] ✅ All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()