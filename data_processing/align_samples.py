"""
Align HMP2 omics layers on shared sample IDs for MOFA2
=======================================================
Layers used: proteomics, taxonomic, metabolomics  (serology + genefamilies excluded)

Steps:
  1. Load the three prepared MOFA2 CSVs
  2. Report per-layer sample counts and pairwise overlaps
  3. Build a master sample list (union of all three layers)
  4. Reindex each layer to the master list  (samples not measured → NaN column)
  5. Report missingness per layer
  6. Save aligned CSVs
"""

import pandas as pd
import numpy as np

LAYERS = {
    "proteomics":   "proteomics_mofa2.csv",
    "taxonomic":    "taxonomic_profiles_mofa2.csv",
    "metabolomics": "metabolomics_mofa2.csv",
}

OUT_SUFFIX = "_aligned.csv"

print("=" * 60)
print("  SAMPLE ALIGNMENT FOR MOFA2")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading prepared layers …")
dfs = {}
for name, path in LAYERS.items():
    dfs[name] = pd.read_csv(path, index_col=0)
    print(f"  {name:15s}: {dfs[name].shape[0]:>6,} features  ×  {dfs[name].shape[1]:>5,} samples")

# ─────────────────────────────────────────────────────────────
# STEP 2 — PAIRWISE OVERLAPS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Pairwise sample overlaps …")
sets = {name: set(df.columns) for name, df in dfs.items()}
names = list(sets.keys())
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        overlap = len(sets[names[i]] & sets[names[j]])
        print(f"  {names[i]:15s}  ∩  {names[j]:15s}:  {overlap:>4} samples")

core3 = set.intersection(*sets.values())
print(f"\n  Shared across ALL 3 layers: {len(core3)} samples")

# ─────────────────────────────────────────────────────────────
# STEP 3 — MASTER SAMPLE LIST (union)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Building master sample list (union) …")
master = sorted(set.union(*sets.values()))
print(f"  Total unique samples across all 3 layers: {len(master)}")
print("""
  MOFA2 handles missing data natively — each view only needs
  values for the samples it actually measured.  Samples absent
  from a given layer will be NaN in that layer's aligned file,
  which MOFA2 treats as 'not observed' rather than 'zero'.
""")

# ─────────────────────────────────────────────────────────────
# STEP 4 — REINDEX EACH LAYER
# ─────────────────────────────────────────────────────────────
print("[STEP 4] Reindexing layers to master sample list …")
aligned = {}
for name, df in dfs.items():
    aligned[name] = df.reindex(columns=master)
    n_missing = aligned[name].isna().all(axis=0).sum()  # samples with all-NaN (not in this layer)
    print(f"  {name:15s}: {df.shape[1]:>5} original  →  {len(master):>5} aligned  "
          f"({len(master) - df.shape[1]:>4} samples added as NaN)")

# ─────────────────────────────────────────────────────────────
# STEP 5 — MISSINGNESS REPORT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Missingness summary per layer …")
print(f"  {'Layer':15s}  {'Samples present':>15}  {'Missing (NaN col)':>17}  {'% covered':>10}")
for name, df in aligned.items():
    present = int(df.notna().any(axis=0).sum())
    missing = len(master) - present
    pct = 100 * present / len(master)
    print(f"  {name:15s}  {present:>15,}  {missing:>17,}  {pct:>9.1f}%")

print(f"\n  Samples present in all 3 layers (full information): {len(core3)}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — SAVE
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Saving aligned CSVs …")
for name, df in aligned.items():
    out_path = name + OUT_SUFFIX
    df.to_csv(out_path)
    print(f"  Saved: {out_path}  ({df.shape[0]:,} features × {df.shape[1]:,} samples)")

print("\nDone. Aligned files ready for MOFA2 input.")
print("Next step: feed proteomics_aligned.csv, taxonomic_aligned.csv,")
print("           metabolomics_aligned.csv into the MOFA2 model.")
