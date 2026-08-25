"""
Prepare HMP2 serology for MOFA2
====================================
Input:  hmp2_serology_Compiled_ELISA_Data.tsv
        Rows    = measurements (Site/Plate/Sample metadata + ELISA assays)
        Columns = serology External IDs (numeric, e.g. 206454) + 'POSITIVE COUNTS'
        Values  = ELISA Units (EU) — continuous, semi-quantitative antibody levels

Output: serology_mofa2.csv  (features × samples, log2(EU + 1) scaled)

Steps (explained at each stage):
  1. Load & inspect raw data
  2. Drop the 'POSITIVE COUNTS' summary column
  3. Drop metadata rows (Site, Plate, Sample)
  4. Keep only EU (quantitative) rows; drop binary Pos. and ASCA Panel rows
  5. Transpose  →  features as rows, samples as columns
  6. Log2(EU + 1) transform
  7. Export

The original file is never modified.
"""

import pandas as pd
import numpy as np

INFILE   = "hmp2_serology_Compiled_ELISA_Data.tsv"
OUTFILE  = "serology_mofa2.csv"

print("=" * 60)
print("  SEROLOGY — MOFA2 PREPARATION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading raw data …")
df = pd.read_csv(INFILE, sep="\t")
print(f"  Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Row labels (Serum ID column): {df['Serum ID'].tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — DROP 'POSITIVE COUNTS' COLUMN
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Dropping 'POSITIVE COUNTS' column …")
print("""
  The last column 'POSITIVE COUNTS' is a row-level summary — it counts
  how many samples were positive for each assay.  It is not a sample and
  must be removed before any sample-level processing.
""")
df = df.drop(columns=["POSITIVE COUNTS"])
print(f"  Columns remaining: {df.shape[1] - 1} sample columns (+ 'Serum ID' label column)")

# ─────────────────────────────────────────────────────────────
# STEP 3 — DROP METADATA ROWS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Dropping metadata rows (Site, Plate, Sample) …")
print("""
  The first three rows contain lab logistics:
    'Site'   — which clinical site collected the blood
    'Plate'  — which ELISA plate was used (batch identifier)
    'Sample' — sequential numbering within the run

  These are not biological measurements and are not needed for MOFA2.
  Batch effects from 'Plate' could in principle be corrected, but with
  only 5 features and a small dataset the risk of over-correction
  outweighs the benefit.
""")
meta_rows = ["Site", "Plate", "Sample"]
df = df[~df["Serum ID"].isin(meta_rows)].copy()
print(f"  Rows remaining: {df.shape[0]}")
print(f"  Row labels now: {df['Serum ID'].tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — KEEP EU ROWS ONLY
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Keeping only EU (quantitative) rows …")
print("""
  Two types of measurement remain:
    EU rows  (e.g. 'IgA ASCA EU')  — continuous ELISA Units, 0–211
    Pos rows (e.g. 'IgA ASCA Pos.') — binary positive/negative call (0 or 1)
    ASCA Panel                       — composite binary summary

  For MOFA2 with Gaussian likelihood (the standard for continuous omics),
  we use only the EU rows.  The binary Pos. rows encode the same biological
  signal (a high EU always corresponds to Pos. = 1) but on a 0/1 scale
  that violates the Gaussian assumption.  Including binary features would
  require switching to Bernoulli likelihood for that view, adding
  complexity for no extra information beyond the EU values.
""")
eu_rows = df[df["Serum ID"].str.contains("EU", na=False)].copy()
dropped = df[~df["Serum ID"].str.contains("EU", na=False)]["Serum ID"].tolist()
print(f"  EU features kept:   {eu_rows['Serum ID'].tolist()}")
print(f"  Rows dropped:       {dropped}")

df = eu_rows

# ─────────────────────────────────────────────────────────────
# STEP 5 — TRANSPOSE
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Setting index and confirming orientation …")
print("""
  MOFA2 expects each view as a features × samples matrix.
  After filtering to EU rows, the data is already features × samples
  (5 EU assays as rows, 211 sample IDs as columns) — no transpose needed.
""")
df = df.set_index("Serum ID")
df = df.apply(pd.to_numeric, errors="coerce")  # ensure numeric
df.index.name = "Feature"
df.columns.name = "Sample"
print(f"  Shape: {df.shape[0]} features × {df.shape[1]} samples")

# Sanity check
n_missing = df.isna().sum().sum()
n_zeros   = (df == 0).sum().sum()
print(f"  NaN values:  {n_missing}")
print(f"  Zero values: {n_zeros}  (genuine zero EU readings — kept, not treated as missing)")

# ─────────────────────────────────────────────────────────────
# STEP 6 — LOG2(EU + 1) TRANSFORM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Applying log2(EU + 1) transform …")
print("""
  EU values are right-skewed: most samples cluster at low values but a
  handful reach 200+.  This skew would cause high-EU outlier samples to
  dominate MOFA2 factors.

  Why log2(x + 1) rather than log2(x):
    • A zero EU is a real measurement (antibody undetected at the limit of
      assay sensitivity), NOT a missing value.  It should remain in the
      matrix as a value, not be converted to NaN.
    • Adding +1 before log avoids log(0) = -inf while keeping zero-EU
      samples at log2(1) = 0, preserving their relative ordering.

  This differs from the proteomics layer where zeros became NaN, because
  the biological meaning is different: proteomics zero = protein absent
  from detection; ELISA zero = antibody level truly at or near zero.
""")
print(f"  Pre-transform value range: {df.min().min():.1f} – {df.max().max():.1f}")
df = np.log2(df + 1)
print(f"  Post-transform range:      {df.min().min():.3f} – {df.max().max():.3f}")
print(f"  Post-transform median:     {df.stack().median():.3f}")

# ─────────────────────────────────────────────────────────────
# STEP 7 — EXPORT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Exporting …")
print(f"""
  Format: features as rows, samples as columns
  Values: log2(EU + 1)
  Sample IDs: numeric serology External IDs (e.g. '206454')
  Note: cross-layer ID alignment (to alphanumeric HMP2 IDs) is handled
        separately when building the final MOFA2 input matrix.
  File: {OUTFILE}
""")
df.to_csv(OUTFILE)

print(f"  Saved: {df.shape[0]} features × {df.shape[1]} samples → {OUTFILE}")
print()
print("=" * 60)
print("  DONE")
print("=" * 60)
print(f"""
  Summary:
    Raw rows:         14  (incl. metadata + binary rows)
    EU features kept: {df.shape[0]}
    Samples:          {df.shape[1]}
    Missing values:   {df.isna().sum().sum()}
    Value range:      log2 {df.min().min():.3f} – {df.max().max():.3f}
    Output file:      {OUTFILE}
""")
