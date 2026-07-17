import os
import pandas as pd

# ── Configure these two paths ─────────────────────────────────────────────────
DATA_FOLDER = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\Data\G5_R21"
REF_CSV     = r"C:\Eminds pros\E-minds projects\NCW Deep Dive\Mapping_ref\g5_mapping_ref.csv"
# ─────────────────────────────────────────────────────────────────────────────

# Step 1: Load mapping ref → direct {original_col: mapped_col}
ref = pd.read_csv(REF_CSV)
mapping = dict(zip(ref["original"].str.strip(), ref["mapped"].str.strip()))

# Step 2: For each CSV — rename cols, resample to 1-min mean, save
out_folder = os.path.join(DATA_FOLDER, "agg_1min")
os.makedirs(out_folder, exist_ok=True)

csvs = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")])
print(f"Found {len(csvs)} CSV files.")

agg_frames = []

for fname in csvs:
    path = os.path.join(DATA_FOLDER, fname)
    df = pd.read_csv(path, low_memory=False)

    # Rename columns using ref (unmapped cols stay as-is)
    df.rename(columns=mapping, inplace=True)

    # Parse DateTime and set as index
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df = df.set_index("DateTime").sort_index()

    # Force all columns to numeric — any strings/mixed values become NaN
    df = df.apply(pd.to_numeric, errors="coerce")

    # Resample to 1-minute mean
    df_agg = df.resample("1min").mean()

    # Save individual 1-min file
    out_path = os.path.join(out_folder, fname.replace(".csv", "_1min.csv"))
    df_agg.to_csv(out_path)
    print(f"  ✓ {fname} → {os.path.basename(out_path)}")

    agg_frames.append(df_agg)

# Step 3: Combine all into one file, sorted by DateTime ascending
combined = pd.concat(agg_frames).sort_index()
combined.index.name = "DateTime"
combined_path = os.path.join(out_folder, "combined_1min.csv")
combined.to_csv(combined_path)

print(f"\nCombined file saved → {combined_path}")
print(f"Total rows: {len(combined)}, Columns: {len(combined.columns)}")