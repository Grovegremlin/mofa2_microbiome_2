"""
Prepare HMP2 proteomics for MOFA2
====================================
Input:  HMP2_proteomics_2pep-pro_1p_FDR_5ppm.tsv
        Rows    = proteins (UniRef-style IDs)
        Columns = samples  (HMP2 sample IDs)
        Values  = semi-quantitative spectral counts (integers; 0 = not detected)

Output: proteomics_mofa2.csv  (features × samples, log2 spectral counts, NaN for
                                missing/non-detected)

Steps (explained at each stage):
  1. Load & inspect raw data
  2. Remove contaminant proteins
  3. Filter low-prevalence proteins  (detected in ≥ 10 % of samples)
  4. Replace 0 → NaN  (not detected ≠ true zero abundance)
  5. Log2-transform non-missing values
  6. Export

The original file is never modified.
"""

import pandas as pd
import numpy as np

INFILE           = "HMP2_proteomics_2pep-pro_1p_FDR_5ppm.tsv"
OUTFILE          = "proteomics_mofa2.csv"
MIN_PREVALENCE   = 0.10    # protein must be detected in ≥ 10 % of samples

print("=" * 60)
print("  PROTEOMICS — MOFA2 PREPARATION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading raw data …")
df = pd.read_csv(INFILE, sep="\t", index_col=0)
n_proteins_raw, n_samples = df.shape
print(f"  Loaded: {n_proteins_raw:,} proteins × {n_samples:,} samples")
print(f"  Value type: semi-quantitative spectral counts (integers ≥ 0)")

nonzero_raw = (df > 0).sum().sum()
sparsity_raw = 1 - nonzero_raw / df.size
print(f"  Zeros (not-detected):   {sparsity_raw*100:.1f}% of all entries")
print(f"  Non-zero entries:       {nonzero_raw:,}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — REMOVE CONTAMINANTS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Removing contaminant proteins …")
print("""
  Contaminant proteins are common environmental or human proteins that
  co-purify during sample preparation (e.g. bovine serum albumin from
  media, human keratins from handling).  They are labelled with a
  'Contaminant_' prefix in the database search results and are not
  informative for microbiome biology.
""")
contam_mask = df.index.str.startswith("Contaminant_")
contam_list = df.index[contam_mask].tolist()
print(f"  Contaminant proteins found: {len(contam_list)}")
for c in contam_list:
    print(f"    {c}")

df = df[~contam_mask].copy()
print(f"\n  After removal: {df.shape[0]:,} proteins × {df.shape[1]:,} samples")

# ─────────────────────────────────────────────────────────────
# STEP 3 — FILTER LOW-PREVALENCE PROTEINS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Filtering low-prevalence proteins …")
print(f"""
  The data is extremely sparse — 96% zeros.  Most proteins appear in only
  a handful of samples (median = 3 samples out of {n_samples}).

  Why this matters for MOFA2:
    • A protein detected in 2–3 samples cannot contribute to a latent
      factor — there is not enough signal to estimate a weight reliably.
    • Keeping thousands of near-zero features inflates the noise floor
      and makes factor interpretation meaningless.

  Threshold: keep proteins detected (spectral count > 0) in at least
  {MIN_PREVALENCE*100:.0f}% of samples  (≥ {int(MIN_PREVALENCE * n_samples)} / {n_samples} samples).
""")

n_detected = (df > 0).sum(axis=1)   # per-protein detection count
min_samples_required = int(np.ceil(MIN_PREVALENCE * n_samples))
keep_mask = n_detected >= min_samples_required

print(f"  Proteins passing filter (≥{min_samples_required} samples): {keep_mask.sum():,}")
print(f"  Proteins removed:                                         {(~keep_mask).sum():,}")

df = df[keep_mask].copy()
print(f"\n  After filter: {df.shape[0]:,} proteins × {df.shape[1]:,} samples")

# ─────────────────────────────────────────────────────────────
# STEP 4 — REPLACE 0 WITH NaN
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Replacing 0 → NaN (not-detected = missing) …")
print("""
  In proteomics, a zero entry does NOT mean the protein has an abundance
  of zero.  It means the protein was below the limit of detection in that
  sample (no peptides were identified meeting the 1% FDR threshold).

  MOFA2 handles missing data natively: it excludes NaN entries from the
  likelihood during training, so non-detection does not bias the factor
  scores.  Leaving zeros as 0 would be incorrect — the model would treat
  them as true measurements and the overwhelming near-zero mass would
  swamp every learned factor.
""")

zeros_before = (df == 0).sum().sum()
df = df.replace(0, np.nan)
print(f"  Zeros converted to NaN: {zeros_before:,}")
missing_pct = df.isna().sum().sum() / df.size * 100
print(f"  Missing (NaN) after replacement: {missing_pct:.1f}% of matrix")

# ─────────────────────────────────────────────────────────────
# STEP 5 — LOG2-TRANSFORM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Log2-transforming non-missing spectral counts …")
print("""
  Spectral counts are semi-quantitative and right-skewed — a few highly
  abundant proteins (housekeeping, ribosomal) have counts orders of
  magnitude above typical detected proteins.

  Why log2:
    • Compresses the dynamic range so that highly abundant proteins do
      not dominate the variance and therefore the MOFA2 factors.
    • log2 is standard in proteomics (each unit = 2× fold change).
    • No pseudocount is needed because zeros have already been set to NaN;
      all remaining values are ≥ 2 (the minimum non-zero count in this
      dataset), so log2 is safe.
""")

# Confirm minimum non-zero before log
min_val = df.min().min()
print(f"  Minimum remaining value (will be log-transformed): {min_val}")

df = np.log2(df)

print(f"  Log2-transformed value range: {df.min().min():.2f} – {df.max().max():.2f}")
print(f"  Median non-missing value: {df.stack().median():.2f}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — EXPORT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Exporting …")
print(f"""
  Format: proteins as rows, samples as columns
  NaN   = protein not detected in that sample (MOFA2 treats as missing)
  Values = log2(spectral count)
  File  : {OUTFILE}
""")

df.to_csv(OUTFILE)

print(f"  Saved: {df.shape[0]:,} proteins × {df.shape[1]:,} samples → {OUTFILE}")
print()
print("=" * 60)
print("  DONE")
print("=" * 60)
print(f"""
  Summary:
    Raw proteins:      {n_proteins_raw:,}
    After contam rm:   {n_proteins_raw - len(contam_list):,}
    After prevalence:  {df.shape[0]:,}   (≥{MIN_PREVALENCE*100:.0f}% of samples)
    Missing in output: {df.isna().sum().sum() / df.size * 100:.1f}%
    Value range:       log2 {df.min().min():.2f} – {df.max().max():.2f}
    Output file:       {OUTFILE}
""")
