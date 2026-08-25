"""
Train MOFA2 on HMP2 multi-omics data
=====================================
Views:   proteomics | taxonomic | metabolomics
Samples: 1,861 (union; each view contributes its measured subset)
Group:   single group  (standard MOFA2, all samples treated independently)
Factors: 15

Steps:
  1. Load the three aligned CSVs  (features × samples, NaN = not measured)
  2. Melt each view to long format and drop NaN rows
  3. Tag each row with its view name and a single group label
  4. Build and train the MOFA2 model
  5. Save the trained model to .hdf5 for downstream analysis
"""

import pandas as pd
import numpy as np
from mofapy2.run.entry_point import entry_point

ALIGNED = {
    "proteomics":   "proteomics_aligned.csv",
    "taxonomic":    "taxonomic_aligned.csv",
    "metabolomics": "metabolomics_aligned.csv",
}

MODEL_OUT  = "hmp2_mofa2_model.hdf5"
N_FACTORS  = 15
SEED       = 42

print("=" * 60)
print("  MOFA2 TRAINING — HMP2 MULTI-OMICS")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading aligned layers …")
dfs = {}
for name, path in ALIGNED.items():
    dfs[name] = pd.read_csv(path, index_col=0)
    n_present = dfs[name].notna().any(axis=0).sum()
    print(f"  {name:15s}: {dfs[name].shape[0]:>6,} features  ×  {n_present:>5,} measured samples")

# ─────────────────────────────────────────────────────────────
# STEP 2+3 — MELT TO LONG FORMAT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Reshaping to long format …")
# mofapy2 expects a DataFrame with columns: sample, group, view, feature, value
long_frames = []
for view_name, df in dfs.items():
    melted = (
        df
        .reset_index()
        .rename(columns={df.index.name or "index": "feature"})
        .melt(id_vars="feature", var_name="sample", value_name="value")
        .dropna(subset=["value"])          # drop rows where sample wasn't measured
    )
    melted["view"]  = view_name
    melted["group"] = "group1"            # single group for standard MOFA2
    long_frames.append(melted)

data_long = pd.concat(long_frames, ignore_index=True)
data_long = data_long[["sample", "group", "view", "feature", "value"]]

print(f"  Total observations: {len(data_long):,}")
print(f"  Unique samples:     {data_long['sample'].nunique():,}")
print(f"  Views:              {data_long['view'].unique().tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — BUILD AND TRAIN
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 3] Configuring MOFA2 (factors={N_FACTORS}) …")
ent = entry_point()

ent.set_data_options(
    scale_groups=False,   # only one group, no inter-group scaling needed
    scale_views=True,     # normalise across views (different value ranges)
)

ent.set_data_df(data_long)

ent.set_model_options(
    factors=N_FACTORS,
    spikeslab_weights=True,   # sparse weights — helps identify key features
    ard_factors=True,         # prune uninformative factors automatically
    ard_weights=True,
)

ent.set_train_options(
    iter=1000,
    convergence_mode="fast",  # stops early when ELBO change < 0.01%
    startELBO=1,
    freqELBO=5,
    seed=SEED,
    verbose=True,
)

print("\n[STEP 4] Training … (this may take several minutes)")
ent.build()
ent.run()

# ─────────────────────────────────────────────────────────────
# STEP 5 — SAVE
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 5] Saving model to {MODEL_OUT} …")
ent.save(MODEL_OUT)
print(f"  Saved: {MODEL_OUT}")
print("\nDone. Next steps:")
print("  - Inspect variance explained per factor per view")
print("  - Correlate factor scores with metadata (disease activity, diet, diagnosis)")
print("  - Examine top feature weights for significant factors")
