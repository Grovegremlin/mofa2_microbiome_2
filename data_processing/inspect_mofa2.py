"""
Inspect trained MOFA2 model — HMP2 multi-omics
===============================================
Produces four sets of plots saved as PNGs:

  1. variance_explained.png  — R² per factor per view (heatmap)
  2. factor_scatter.png      — Factor 1 vs Factor 2 coloured by diagnosis
  3. factor_metadata_corr.png — Spearman r between factors and clinical metadata
  4. top_weights_fN.png      — Top weighted features per view for the top 3 factors
"""

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

MODEL_FILE = "hmp2_mofa2_model.hdf5"
META_FILE  = "hmp2_metadata_2018-08-20.csv"

VIEWS      = ["proteomics", "taxonomic", "metabolomics"]
VIEW_COLORS = {"proteomics": "#E07B54", "taxonomic": "#5B8DB8", "metabolomics": "#6BAE75"}
DIAG_COLORS = {"CD": "#D62728", "UC": "#1F77B4", "nonIBD": "#2CA02C"}

# Continuous metadata columns to correlate with factors
CONT_META = ["week_num", "Age at diagnosis", "hbi", "sccai",
             "Tube B:Fecal Calprotectin", "SES-CD Score", "SIBDQ Score"]

print("=" * 60)
print("  MOFA2 INSPECTION — HMP2")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
print("\n[1] Loading model …")
with h5py.File(MODEL_FILE, "r") as f:
    # Factor scores: shape (n_factors, n_samples)
    Z = f["expectations/Z/group1"][:]
    sample_ids = [s.decode() for s in f["samples/group1"][:]]

    # Weights per view: shape (n_factors, n_features)
    W = {}
    feature_names = {}
    for view in VIEWS:
        W[view] = f[f"expectations/W/{view}"][:]
        feature_names[view] = [s.decode() for s in f[f"features/{view}"][:]]

    # Variance explained: shape (n_views, n_factors) — stored as (n_factors, n_views) in group1
    r2 = f["variance_explained/r2_per_factor/group1"][:]  # (n_views, n_factors)

n_factors = Z.shape[0]
n_samples  = Z.shape[1]
print(f"  Factors: {n_factors}  |  Samples: {n_samples}")
print(f"  Views:   {VIEWS}")

# Factor scores → DataFrame (samples × factors)
factor_df = pd.DataFrame(Z.T, index=sample_ids,
                          columns=[f"Factor{i+1}" for i in range(n_factors)])

# Variance explained → DataFrame (views × factors)
r2_df = pd.DataFrame(r2, index=VIEWS,
                      columns=[f"Factor{i+1}" for i in range(n_factors)])
print("\nVariance explained (%) per view summed across all factors:")
for view in VIEWS:
    print(f"  {view:15s}: {r2_df.loc[view].sum():.1f}%")

# ─────────────────────────────────────────────────────────────
# PLOT 1 — VARIANCE EXPLAINED HEATMAP
# ─────────────────────────────────────────────────────────────
print("\n[2] Plotting variance explained …")
fig, ax = plt.subplots(figsize=(14, 3))
sns.heatmap(r2_df, ax=ax, cmap="YlOrRd", annot=True, fmt=".1f",
            linewidths=0.5, cbar_kws={"label": "R² (%)"})
ax.set_title("MOFA2 — Variance Explained per Factor per View", fontsize=13, pad=10)
ax.set_xlabel("Factor")
ax.set_ylabel("View")
plt.tight_layout()
plt.savefig("variance_explained.png", dpi=150)
plt.close()
print("  Saved: variance_explained.png")

# ─────────────────────────────────────────────────────────────
# MERGE FACTOR SCORES WITH METADATA
# ─────────────────────────────────────────────────────────────
print("\n[3] Merging with metadata …")
meta = pd.read_csv(META_FILE, low_memory=False)
# Keep one row per sample (External ID is the link to factor_df index)
meta_dedup = meta.drop_duplicates(subset="External ID").set_index("External ID")

merged = factor_df.join(meta_dedup[["diagnosis", "Participant ID", "week_num",
                                     "Age at diagnosis", "Antibiotics",
                                     "hbi", "sccai",
                                     "Tube B:Fecal Calprotectin",
                                     "SES-CD Score", "SIBDQ Score"]],
                         how="left")
print(f"  Samples with metadata: {merged['diagnosis'].notna().sum()} / {len(merged)}")

# ─────────────────────────────────────────────────────────────
# PLOT 2 — FACTOR SCATTER (F1 vs F2) coloured by diagnosis
# ─────────────────────────────────────────────────────────────
print("\n[4] Plotting factor scatter …")
fig, ax = plt.subplots(figsize=(8, 6))
for diag, color in DIAG_COLORS.items():
    sub = merged[merged["diagnosis"] == diag]
    ax.scatter(sub["Factor1"], sub["Factor2"], c=color, label=diag,
               alpha=0.5, s=18, edgecolors="none")
ax.set_xlabel("Factor 1")
ax.set_ylabel("Factor 2")
ax.set_title("MOFA2 Factor 1 vs Factor 2 — coloured by diagnosis")
ax.legend(title="Diagnosis")
plt.tight_layout()
plt.savefig("factor_scatter.png", dpi=150)
plt.close()
print("  Saved: factor_scatter.png")

# ─────────────────────────────────────────────────────────────
# PLOT 3 — FACTOR × METADATA CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────
print("\n[5] Computing factor–metadata correlations …")
factor_cols = [f"Factor{i+1}" for i in range(n_factors)]
corr_rows = []
pval_rows = []

for meta_col in CONT_META:
    if meta_col not in merged.columns:
        continue
    row_r, row_p = [], []
    for fc in factor_cols:
        valid = merged[[fc, meta_col]].dropna()
        if len(valid) < 10:
            row_r.append(np.nan)
            row_p.append(np.nan)
        else:
            r, p = stats.spearmanr(valid[fc], valid[meta_col])
            row_r.append(r)
            row_p.append(p)
    corr_rows.append(row_r)
    pval_rows.append(row_p)

available_meta = [c for c in CONT_META if c in merged.columns]
corr_df = pd.DataFrame(corr_rows, index=available_meta, columns=factor_cols)
pval_df = pd.DataFrame(pval_rows, index=available_meta, columns=factor_cols)

fig, ax = plt.subplots(figsize=(14, 4))
sns.heatmap(corr_df, ax=ax, cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
            annot=True, fmt=".2f", linewidths=0.5,
            cbar_kws={"label": "Spearman r"})
# Mark significant cells (p < 0.05) with a star
for i, meta_col in enumerate(corr_df.index):
    for j, fc in enumerate(factor_cols):
        p = pval_df.loc[meta_col, fc]
        if pd.notna(p) and p < 0.05:
            ax.text(j + 0.5, i + 0.85, "*", ha="center", va="center",
                    fontsize=9, color="black")
ax.set_title("Spearman correlation: MOFA2 factors vs clinical metadata  (* p<0.05)",
             fontsize=12, pad=10)
ax.set_xlabel("Factor")
plt.tight_layout()
plt.savefig("factor_metadata_corr.png", dpi=150)
plt.close()
print("  Saved: factor_metadata_corr.png")

# ─────────────────────────────────────────────────────────────
# PLOT 4 — TOP WEIGHTS for the 3 highest-variance factors
# ─────────────────────────────────────────────────────────────
print("\n[6] Plotting top feature weights …")
# Rank factors by total R² across views
total_r2 = r2_df.sum(axis=0)
top_factors = total_r2.nlargest(3).index.tolist()
print(f"  Top 3 factors by total R²: {top_factors}")
print(f"  R² values: {total_r2[top_factors].round(1).to_dict()}")

for fi, factor in enumerate(top_factors):
    fig, axes = plt.subplots(1, len(VIEWS), figsize=(5 * len(VIEWS), 5))
    fig.suptitle(f"{factor} — Top 10 Feature Weights per View", fontsize=13)
    factor_idx = int(factor.replace("Factor", "")) - 1

    for ax, view in zip(axes, VIEWS):
        weights = W[view][factor_idx, :]
        feat    = feature_names[view]
        df_w = pd.DataFrame({"feature": feat, "weight": weights})
        # top 10 by absolute weight
        df_top = df_w.reindex(df_w["weight"].abs().nlargest(10).index)
        df_top = df_top.sort_values("weight")
        colors = ["#D62728" if w > 0 else "#1F77B4" for w in df_top["weight"]]
        ax.barh(range(len(df_top)), df_top["weight"], color=colors)
        ax.set_yticks(range(len(df_top)))
        ax.set_yticklabels(df_top["feature"], fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(view, color=VIEW_COLORS[view], fontweight="bold")
        ax.set_xlabel("Weight")

    plt.tight_layout()
    out = f"top_weights_{factor.lower()}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")

print("\nAll plots saved. Summary:")
print(f"  variance_explained.png   — which factors matter in which views")
print(f"  factor_scatter.png       — sample positions by diagnosis")
print(f"  factor_metadata_corr.png — clinical associations (* = p<0.05)")
print(f"  top_weights_factorN.png  — biological drivers per factor")
