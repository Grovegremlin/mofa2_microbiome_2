"""
Metabolomics Data Overview
==========================
File: HMP2_metabolomics_w_metadata.biom

This script provides a structured overview of the HMP2 untargeted metabolomics dataset:
  1. Basic structure (samples, features, sparsity)
  2. What the quantities represent
  3. LC-MS method breakdown
  4. Named vs unnamed features
  5. QC reliability (CV distribution)
  6. Abundance distribution & top named metabolites
  7. Per-method feature counts
"""

import biom
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter

# ─────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────
print("Loading BIOM table …")
t = biom.load_table("HMP2_metabolomics_w_metadata.biom")

n_features, n_samples = t.shape
print(f"\n{'='*60}")
print("  HMP2 UNTARGETED METABOLOMICS — DATA OVERVIEW")
print(f"{'='*60}")

# ─────────────────────────────────────────────
# 2. BASIC STRUCTURE
# ─────────────────────────────────────────────
print(f"\n[1] BASIC STRUCTURE")
print(f"    Features (metabolic ions): {n_features:,}")
print(f"    Samples:                   {n_samples:,}")

# Convert to dense numpy matrix for stats
mat = t.matrix_data.toarray()   # shape: (features, samples)

# Sparsity
n_zeros   = np.sum(mat == 0)
total     = mat.size
sparsity  = n_zeros / total * 100
print(f"    Total data cells:          {total:,}")
print(f"    Zero / missing values:     {n_zeros:,}  ({sparsity:.1f}%)")

# ─────────────────────────────────────────────
# 3. WHAT THE QUANTITIES MEAN
# ─────────────────────────────────────────────
print(f"\n[2] WHAT THE QUANTITIES REPRESENT")
print("""
    The values are LC-MS peak intensities (arbitrary units).

    Each feature is defined by:
      • m/z  — mass-to-charge ratio (identifies the ion)
      • RT   — retention time in minutes (separates ions chromatographically)
      • Method — the LC-MS platform used (see section 4)

    Intensity is proportional to the abundance of the molecule in the
    sample, but IS NOT an absolute concentration because:
      • Different molecules ionise with different efficiencies
      • Suppression/enhancement effects vary by matrix
      • Values are therefore RELATIVE (semi-quantitative)

    For cross-sample comparisons, data should be normalised (e.g. log
    transform, probabilistic quotient normalisation, or TIC normalisation).
    A value of 0 typically means the feature was not detected in that sample
    (below limit of detection), NOT that the metabolite is truly absent.
""")

# ─────────────────────────────────────────────
# 4. METADATA FIELDS
# ─────────────────────────────────────────────
print(f"[3] OBSERVATION (FEATURE) METADATA FIELDS")
meta_keys = list(dict(t.metadata(axis="observation")[0]).keys())
field_descriptions = {
    "RT":                        "Retention time (minutes) on the LC column",
    "m/z":                       "Mass-to-charge ratio of the detected ion",
    "Metabolite":                "Named metabolite (if annotated; otherwise 'NA')",
    "HMDB (*Representative ID)": "Human Metabolome Database ID for cross-referencing",
    "Pooled QC sample CV":       "Coefficient of variation across pooled QC runs — lower = more reproducible",
    "Method":                    "LC-MS platform used to detect this feature",
}
for k in meta_keys:
    print(f"    {k:<35} {field_descriptions.get(k, '')}")

# ─────────────────────────────────────────────
# 5. LC-MS METHOD BREAKDOWN
# ─────────────────────────────────────────────
print(f"\n[4] LC-MS METHODS")
method_desc = {
    "C18-neg":   "Reverse-phase C18 column, negative ionisation → lipids, fatty acids, organic acids",
    "C8-pos":    "Reverse-phase C8 column, positive ionisation  → lipids, sphingolipids, acylcarnitines",
    "HILIC-neg": "Hydrophilic interaction, negative ionisation  → polar metabolites (nucleotides, sugars)",
    "HILIC-pos": "Hydrophilic interaction, positive ionisation  → amino acids, polyamines, B-vitamins",
    "":          "No method recorded",
}

obs_meta   = [dict(m) for m in t.metadata(axis="observation")]
methods    = [m.get("Method", "") for m in obs_meta]
method_cnt = Counter(methods)

for meth, cnt in sorted(method_cnt.items(), key=lambda x: -x[1]):
    label = meth if meth else "(blank)"
    desc  = method_desc.get(meth, "")
    print(f"    {label:<12}  {cnt:>6,} features   {desc}")

# ─────────────────────────────────────────────
# 6. NAMED vs UNNAMED FEATURES
# ─────────────────────────────────────────────
print(f"\n[5] FEATURE ANNOTATION")
metabolite_names = [m.get("Metabolite", "NA") for m in obs_meta]
named   = [n for n in metabolite_names if n and n.strip() not in ("NA", "")]
unnamed = n_features - len(named)
print(f"    Named / annotated features:   {len(named):,}  ({len(named)/n_features*100:.1f}%)")
print(f"    Unnamed (m/z + RT only):      {unnamed:,}  ({unnamed/n_features*100:.1f}%)")
print("""
    Most features are UNANNOTATED — they are real, reproducible signals
    but haven't been matched to a known metabolite yet.  This is normal
    in untargeted metabolomics.  The named subset is the most immediately
    interpretable.
""")

# ─────────────────────────────────────────────
# 7. QC: POOLED CV DISTRIBUTION
# ─────────────────────────────────────────────
print(f"[6] QC — POOLED SAMPLE COEFFICIENT OF VARIATION (CV)")
cvs_raw = [m.get("Pooled QC sample CV", None) for m in obs_meta]
cvs = []
for v in cvs_raw:
    try:
        cvs.append(float(v))
    except (TypeError, ValueError):
        pass

cvs = np.array(cvs)
print(f"    Features with CV data: {len(cvs):,}")
if len(cvs):
    print(f"    Median CV:  {np.median(cvs):.3f}  ({np.median(cvs)*100:.1f}%)")
    print(f"    Mean CV:    {np.mean(cvs):.3f}  ({np.mean(cvs)*100:.1f}%)")
    print(f"    CV < 0.20 (high-quality):  {np.sum(cvs < 0.20):,}  ({np.sum(cvs < 0.20)/len(cvs)*100:.1f}%)")
    print(f"    CV < 0.30 (acceptable):    {np.sum(cvs < 0.30):,}  ({np.sum(cvs < 0.30)/len(cvs)*100:.1f}%)")
    print("""
    The CV measures how reproducible a measurement is across pooled QC
    injections (aliquots of all samples mixed together).  Lower is better.
    A CV < 0.20 (20%) is typically the threshold for high-confidence features.
""")

# ─────────────────────────────────────────────
# 8. ABUNDANCE STATS
# ─────────────────────────────────────────────
print(f"[7] ABUNDANCE STATISTICS (non-zero values only)")
nonzero = mat[mat > 0]
print(f"    Min intensity:    {nonzero.min():.2e}")
print(f"    Max intensity:    {nonzero.max():.2e}")
print(f"    Median intensity: {np.median(nonzero):.2e}")
print(f"    Mean intensity:   {np.mean(nonzero):.2e}")
print("""
    The dynamic range spans several orders of magnitude — log10 transformation
    is strongly recommended before any downstream analysis (PCA, MOFA2, etc.).
""")

# ─────────────────────────────────────────────
# 9. TOP NAMED METABOLITES BY MEAN ABUNDANCE
# ─────────────────────────────────────────────
print(f"[8] TOP 20 NAMED METABOLITES (by mean intensity across samples)")

# Build a DataFrame for named features only
named_idx = [i for i, n in enumerate(metabolite_names) if n and n.strip() not in ("NA", "")]
named_mat  = mat[named_idx, :]            # (named_features, samples)
named_labs = [metabolite_names[i] for i in named_idx]
methods_named = [methods[i] for i in named_idx]

mean_abund = named_mat.mean(axis=1)
top20_idx  = np.argsort(mean_abund)[::-1][:20]

df_top = pd.DataFrame({
    "Metabolite": [named_labs[i] for i in top20_idx],
    "Method":     [methods_named[i] for i in top20_idx],
    "Mean Intensity": [mean_abund[i] for i in top20_idx],
    "Detection Rate (%)": [np.sum(named_mat[i, :] > 0) / n_samples * 100 for i in top20_idx],
})
print(df_top.to_string(index=False))

# ─────────────────────────────────────────────
# 10. SAMPLE-LEVEL STATS
# ─────────────────────────────────────────────
print(f"\n[9] SAMPLE-LEVEL SUMMARY")
sample_totals   = mat.sum(axis=0)
sample_detected = (mat > 0).sum(axis=0)   # features detected per sample
print(f"    Total intensity per sample — min: {sample_totals.min():.2e}  "
      f"max: {sample_totals.max():.2e}  median: {np.median(sample_totals):.2e}")
print(f"    Features detected per sample — min: {sample_detected.min():,}  "
      f"max: {sample_detected.max():,}  median: {np.median(sample_detected):,.0f}")

# ─────────────────────────────────────────────
# 11. FIGURES
# ─────────────────────────────────────────────
print("\nGenerating overview figures …")

fig = plt.figure(figsize=(18, 14))
fig.suptitle("HMP2 Untargeted Metabolomics — Overview", fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- Panel A: Method breakdown (pie) ---
ax_a = fig.add_subplot(gs[0, 0])
m_labels = [k if k else "(blank)" for k in method_cnt.keys()]
m_counts = list(method_cnt.values())
ax_a.pie(m_counts, labels=m_labels, autopct="%1.1f%%", startangle=140,
         textprops={"fontsize": 8})
ax_a.set_title("A) Features per LC-MS Method", fontweight="bold")

# --- Panel B: Annotation status (pie) ---
ax_b = fig.add_subplot(gs[0, 1])
ax_b.pie([len(named), unnamed],
         labels=["Named\nmetabolites", "Unannotated\nfeatures"],
         autopct="%1.1f%%", colors=["#4C72B0", "#cccccc"],
         startangle=90, textprops={"fontsize": 9})
ax_b.set_title("B) Feature Annotation Status", fontweight="bold")

# --- Panel C: CV distribution ---
ax_c = fig.add_subplot(gs[0, 2])
if len(cvs):
    ax_c.hist(cvs[cvs <= 1.0], bins=50, color="#DD8452", edgecolor="white", linewidth=0.4)
    ax_c.axvline(0.20, color="green",  linestyle="--", label="CV = 0.20 (high quality)")
    ax_c.axvline(0.30, color="orange", linestyle="--", label="CV = 0.30 (acceptable)")
    ax_c.set_xlabel("Pooled QC CV")
    ax_c.set_ylabel("Number of features")
    ax_c.set_title("C) QC Reproducibility (CV)", fontweight="bold")
    ax_c.legend(fontsize=7)

# --- Panel D: Log10 intensity distribution ---
ax_d = fig.add_subplot(gs[1, 0])
log_vals = np.log10(nonzero)
ax_d.hist(log_vals, bins=80, color="#55A868", edgecolor="white", linewidth=0.3)
ax_d.set_xlabel("log₁₀(intensity)")
ax_d.set_ylabel("Count")
ax_d.set_title("D) Intensity Distribution\n(non-zero values)", fontweight="bold")

# --- Panel E: Features detected per sample ---
ax_e = fig.add_subplot(gs[1, 1])
ax_e.hist(sample_detected, bins=40, color="#8172B2", edgecolor="white", linewidth=0.3)
ax_e.set_xlabel("Features detected per sample")
ax_e.set_ylabel("Number of samples")
ax_e.set_title("E) Detection Breadth\nper Sample", fontweight="bold")

# --- Panel F: Top 15 named metabolites ---
ax_f = fig.add_subplot(gs[1, 2])
top15 = top20_idx[:15]
labels_f = [named_labs[i] for i in top15]
vals_f   = [mean_abund[i] for i in top15]
ax_f.barh(labels_f[::-1], vals_f[::-1], color="#C44E52")
ax_f.set_xlabel("Mean intensity")
ax_f.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1e}"))
ax_f.tick_params(axis="y", labelsize=7)
ax_f.set_title("F) Top 15 Named Metabolites\n(mean intensity)", fontweight="bold")

out = "metabolomics_overview.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
plt.show()

print(f"\n{'='*60}")
print("  SUMMARY")
print(f"{'='*60}")
print(f"""
  • {n_features:,} LC-MS features across {n_samples:,} patient samples
  • Values are SEMI-QUANTITATIVE peak intensities (not concentrations)
  • 4 complementary LC-MS methods capture different chemical classes
  • Only {len(named):,} features ({len(named)/n_features*100:.1f}%) are annotated with a known metabolite name
  • The remaining {unnamed:,} are real but currently unannotated ions
  • {sparsity:.0f}% of the matrix is zero (feature not detected in that sample)
  • Log10 transform before MOFA2 / PCA to handle the wide dynamic range
  • Filter to CV < 0.20–0.30 for high-confidence features before analysis
""")
