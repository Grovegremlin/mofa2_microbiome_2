"""
Prepare genefamilies.tsv for MOFA2
====================================
Input:  genefamilies.tsv  (HUMAnN3 output — UniRef90 gene families, RPK units)
Output: genefamilies_mofa2.csv  (features × samples, log10-CPM, filtered)

Steps (with printed explanation at each stage):
  1. Load & inspect raw data
  2. Keep community-level rows only (drop species-stratified |species rows)
  3. Remove uninformative special rows (UNMAPPED, UNGROUPED, UNINTEGRATED)
  4. Strip _P suffix from sample IDs to match other omics layers
  5. Normalise RPK → CPM (copies per million) — makes samples comparable
  6. Filter low-prevalence features (present in < 10% of samples)
  7. Log10 transform — compresses the dynamic range
  8. Export

Original file is never modified.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

INFILE            = "genefamilies.tsv"
OUTFILE           = "genefamilies_mofa2.csv"
MIN_PREVALENCE    = 0.10   # feature must be non-zero in ≥ 10% of samples
LOG_PSEUDOCOUNT   = 1.0    # added before log10 to avoid log(0)

print("=" * 60)
print("  GENEFAMILIES — MOFA2 PREPARATION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading raw data …")
print("  (905k rows × 82 samples — this may take ~30 s)")
df = pd.read_csv(INFILE, sep="\t", index_col=0)
print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]:,} samples")

# ─────────────────────────────────────────────────────────────
# STEP 2 — KEEP COMMUNITY-LEVEL ROWS ONLY
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Separating community-level vs species-stratified rows …")
print("""
  The file contains two row types mixed together:
    - Community-level: e.g. 'UniRef90_R9HYF9'
        → total RPK for this gene family across ALL bacteria in the sample
        → THIS is what we want for MOFA2

    - Species-stratified: e.g. 'UniRef90_R9HYF9|g__Bacteroides.s__Bacteroides_vulgatus'
        → RPK attributed to a specific species for that gene family
        → useful for detailed attribution but redundant for MOFA2 —
          the information is already captured by the community total +
          the taxonomic profiles layer
""")

mask_stratified = df.index.str.contains(r"\|", na=False)
community = df[~mask_stratified].copy()
n_stratified = mask_stratified.sum()

print(f"  Community-level rows kept:     {len(community):,}")
print(f"  Species-stratified rows dropped: {n_stratified:,}")

# ─────────────────────────────────────────────────────────────
# STEP 3 — REMOVE SPECIAL ROWS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Removing special / uninformative rows …")
print("""
  HUMAnN3 adds special summary rows that are not real gene families:
    - UNMAPPED    → reads that couldn't be assigned to any gene
    - UNGROUPED   → reads assigned to a gene but not to a pathway
    - UNINTEGRATED → similar bookkeeping row
  These tell us about data quality but are not biological features
  to include in a MOFA2 model.
""")

special_prefixes = ("UNMAPPED", "UNGROUPED", "UNINTEGRATED")
mask_special = community.index.str.startswith(special_prefixes)
removed_special = community[mask_special].index.tolist()
community = community[~mask_special].copy()

if removed_special:
    for r in removed_special:
        print(f"  Removed: {r}")
else:
    print("  None found (already absent).")
print(f"  Rows remaining: {len(community):,}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — STRIP _P SUFFIX FROM SAMPLE IDs
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Stripping '_P' suffix from sample IDs …")
print("""
  Every sample ID ends in '_P' (e.g. 'CSM5FZ3T_P').
  This suffix is a HUMAnN batch/processing tag and is NOT present in
  the other omics layers (metabolomics, proteomics, serology).
  Stripping it now means sample IDs will align correctly when all
  layers are combined for MOFA2.
""")

old_cols = list(community.columns)
new_cols = [c[:-2] if c.endswith("_P") else c for c in old_cols]
n_stripped = sum(1 for o, n in zip(old_cols, new_cols) if o != n)
community.columns = new_cols
print(f"  Stripped suffix from {n_stripped}/{len(old_cols)} sample IDs")
print(f"  Example: '{old_cols[0]}' → '{new_cols[0]}'")

# ─────────────────────────────────────────────────────────────
# STEP 5 — NORMALISE RPK → CPM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Normalising RPK → CPM (copies per million) …")
print("""
  The raw values are in RPK (Reads Per Kilobase):
      reads mapping to this gene family ÷ gene length in kb

  RPK values are NOT comparable across samples because sequencing
  depth varies — one sample may have 10M total reads, another 50M.
  A gene with RPK=100 in both samples means very different things
  if one sample has 10× more total reads.

  Solution → CPM (Copies Per Million):
      CPM = (RPK / sum_of_all_RPK_in_sample) × 1,000,000

  Now every sample sums to 1,000,000 and values reflect the
  RELATIVE functional capacity of each gene family, comparable
  across all 82 samples.
""")

sample_totals = community.sum(axis=0)
print("  RPK totals per sample (before normalisation):")
print(f"    Min: {sample_totals.min():,.0f}  Max: {sample_totals.max():,.0f}  "
      f"Median: {sample_totals.median():,.0f}")

cpm = community.div(sample_totals, axis=1) * 1_000_000
cpm_totals = cpm.sum(axis=0)
print(f"  CPM totals per sample after normalisation (should all be ~1,000,000):")
print(f"    Min: {cpm_totals.min():.0f}  Max: {cpm_totals.max():.0f}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — FILTER LOW-PREVALENCE FEATURES
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 6] Filtering low-prevalence features (threshold: {MIN_PREVALENCE*100:.0f}% of samples) …")
print(f"""
  The data is 92.7% zeros — most gene families are absent in most samples.
  Many of these are rare, sample-specific genes that carry no useful
  cross-sample signal for MOFA2 (they would add noise, not signal).

  Rule: keep only gene families detected (CPM > 0) in at least
  {MIN_PREVALENCE*100:.0f}% of samples = at least {int(np.ceil(MIN_PREVALENCE * len(new_cols)))} of {len(new_cols)} samples.

  Features that fail this are not 'deleted' — the original file is
  untouched. They are simply excluded from the MOFA2 input matrix.
""")

n_samples    = cpm.shape[1]
min_samples  = int(np.ceil(MIN_PREVALENCE * n_samples))
prevalence   = (cpm > 0).sum(axis=1)           # how many samples each feature appears in
mask_keep    = prevalence >= min_samples

cpm_filtered = cpm[mask_keep].copy()
n_before = len(cpm)
n_after  = len(cpm_filtered)
print(f"  Before filter: {n_before:,} features")
print(f"  After filter:  {n_after:,} features  ({n_after/n_before*100:.1f}% retained)")
print(f"  Dropped:       {n_before - n_after:,} features (present in < {min_samples} samples)")

# ─────────────────────────────────────────────────────────────
# STEP 7 — LOG10 TRANSFORM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Log10 transform …")
print(f"""
  CPM values span a huge dynamic range:
    non-zero min → {cpm_filtered.values[cpm_filtered.values > 0].min():.2f} CPM
    max          → {cpm_filtered.values.max():,.2f} CPM

  MOFA2 (and most linear models) assume roughly symmetric, not
  heavily skewed distributions. Log10 compresses the range and
  brings the data much closer to a normal-like distribution.

  We add a pseudocount of {LOG_PSEUDOCOUNT} before taking log10 so that
  exact zeros become log10({LOG_PSEUDOCOUNT}) = 0.0 (not −∞).

      value_transformed = log10(CPM + {LOG_PSEUDOCOUNT})
""")

log_df = np.log10(cpm_filtered + LOG_PSEUDOCOUNT)

vals_before = cpm_filtered.values[cpm_filtered.values > 0]
vals_after  = log_df.values.flatten()
print(f"  Before log10 — median non-zero CPM: {np.median(vals_before):.2f}")
print(f"  After  log10 — median value:        {np.median(vals_after):.4f}")
print(f"  After  log10 — range: {vals_after.min():.4f} → {vals_after.max():.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 8 — EXPORT
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 8] Exporting to '{OUTFILE}' …")
log_df.to_csv(OUTFILE)
print(f"  Saved: {log_df.shape[0]:,} features × {log_df.shape[1]:,} samples")
print(f"  File: {OUTFILE}")

# ─────────────────────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────────────────────
print("\nGenerating QC figures …")

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Genefamilies — Processing QC", fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# A: Raw RPK distribution (non-zero, log10)
ax_a = fig.add_subplot(gs[0, 0])
raw_nonzero = community.values[community.values > 0]
ax_a.hist(np.log10(raw_nonzero), bins=60, color="#4C72B0", edgecolor="white", lw=0.3)
ax_a.set_xlabel("log₁₀(RPK)")
ax_a.set_ylabel("Count")
ax_a.set_title("A) Raw RPK distribution\n(non-zero values)", fontweight="bold")

# B: CPM distribution after normalisation (non-zero, log10)
ax_b = fig.add_subplot(gs[0, 1])
cpm_nonzero = cpm_filtered.values[cpm_filtered.values > 0]
ax_b.hist(np.log10(cpm_nonzero), bins=60, color="#DD8452", edgecolor="white", lw=0.3)
ax_b.set_xlabel("log₁₀(CPM)")
ax_b.set_ylabel("Count")
ax_b.set_title("B) CPM after normalisation\n(non-zero, pre-log transform)", fontweight="bold")

# C: Final log10 distribution
ax_c = fig.add_subplot(gs[0, 2])
ax_c.hist(log_df.values.flatten(), bins=60, color="#55A868", edgecolor="white", lw=0.3)
ax_c.set_xlabel("log₁₀(CPM + 1)")
ax_c.set_ylabel("Count")
ax_c.set_title("C) Final transformed values\n(MOFA2 input)", fontweight="bold")

# D: Prevalence distribution before filter
ax_d = fig.add_subplot(gs[1, 0])
ax_d.hist(prevalence.values, bins=50, color="#8172B2", edgecolor="white", lw=0.3)
ax_d.axvline(min_samples, color="red", linestyle="--",
             label=f"Cut-off: {min_samples} samples ({MIN_PREVALENCE*100:.0f}%)")
ax_d.set_xlabel("Samples with non-zero detection")
ax_d.set_ylabel("Number of features")
ax_d.set_title("D) Feature prevalence\n(before filter)", fontweight="bold")
ax_d.legend(fontsize=7)

# E: Per-sample RPK totals
ax_e = fig.add_subplot(gs[1, 1])
ax_e.bar(range(len(sample_totals)), sorted(sample_totals.values), color="#C44E52", width=1.0)
ax_e.set_xlabel("Samples (sorted)")
ax_e.set_ylabel("Total RPK")
ax_e.set_title("E) Sequencing depth per sample\n(why CPM normalisation is needed)", fontweight="bold")
ax_e.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

# F: Per-sample feature count after filtering
ax_f = fig.add_subplot(gs[1, 2])
detected_per_sample = (log_df > 0).sum(axis=0)
ax_f.hist(detected_per_sample.values, bins=20, color="#64B5CD", edgecolor="white", lw=0.3)
ax_f.set_xlabel("Features detected per sample")
ax_f.set_ylabel("Number of samples")
ax_f.set_title("F) Detection breadth per sample\n(filtered, log-transformed matrix)", fontweight="bold")

outfig = "genefamilies_processing_qc.png"
plt.savefig(outfig, dpi=150, bbox_inches="tight")
print(f"  Saved: {outfig}")

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  SUMMARY")
print(f"{'='*60}")
print(f"""
  Input:   905,491 rows × 82 samples (raw RPK)
  Output:  {n_after:,} features × {len(new_cols):,} samples (log10-CPM)

  Steps applied:
    ✓ Dropped {n_stratified:,} species-stratified rows (kept community-level)
    ✓ Removed {len(removed_special)} special rows (UNMAPPED/UNGROUPED/UNINTEGRATED)
    ✓ Stripped '_P' suffix from all {n_stripped} sample IDs
    ✓ Normalised RPK → CPM (each sample sums to 1,000,000)
    ✓ Filtered to features present in ≥{MIN_PREVALENCE*100:.0f}% of samples
    ✓ log10(CPM + 1) transform applied
    ✓ Original file untouched

  Ready for MOFA2:  {OUTFILE}
  Note: 82 samples here vs 546 in metabolomics — sample overlap
  must be resolved when building the combined MOFA2 input.
""")
