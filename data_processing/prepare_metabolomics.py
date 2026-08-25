"""
Prepare HMP2 untargeted metabolomics for MOFA2
===============================================
Input:  HMP2_metabolomics_w_metadata.biom
        Rows    = metabolic features (LC-MS ions identified by m/z + RT + method)
        Columns = HMP2 sample IDs  (e.g. HSM5FZBJ)
        Values  = LC-MS peak intensities  (arbitrary units, semi-quantitative)

Output: metabolomics_mofa2.csv  (features × samples, log10-transformed
                                  TIC-normalised intensities; NaN = not detected)

Steps (explained at each stage):
  1. Load & inspect raw data
  2. Remove features with no LC-MS method annotation  (4 artefact entries)
  3. QC filter  — keep features with pooled-QC CV < 0.20  (reproducible only)
  4. Prevalence filter  — keep features detected in ≥ 20% of samples
  5. TIC normalisation  — correct for sample-to-sample loading differences
  6. Log10-transform non-zero values
  7. Replace 0 → NaN  (not-detected ≠ true zero)
  8. Variance filter  — keep top 5 000 features by MAD  (most informative)
  9. Export

The original BIOM file is never modified.
"""

import biom
import numpy as np
import pandas as pd
from collections import Counter

INFILE          = "HMP2_metabolomics_w_metadata.biom"
OUTFILE         = "metabolomics_mofa2.csv"
CV_THRESHOLD    = 0.20   # keep features with pooled-QC CV strictly below this
MIN_PREVALENCE  = 0.20   # feature must be detected in ≥ 20% of samples
TOP_N_FEATURES  = 5000   # keep top-N most variable features by MAD

print("=" * 60)
print("  METABOLOMICS — MOFA2 PREPARATION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading BIOM table …")
t = biom.load_table(INFILE)
n_features_raw, n_samples = t.shape
print(f"  Loaded: {n_features_raw:,} features × {n_samples:,} samples")

# Extract dense matrix, IDs and per-feature metadata
mat      = t.matrix_data.toarray().astype(float)   # shape: (features, samples)
obs_ids  = list(t.ids(axis="observation"))
samp_ids = list(t.ids(axis="sample"))
obs_meta = [dict(m) for m in t.metadata(axis="observation")]

sparsity = np.sum(mat == 0) / mat.size * 100
nonzero  = mat[mat > 0]
print(f"  Sparsity: {sparsity:.1f}% zeros")
print(f"  Intensity range (non-zero): {nonzero.min():.2e} – {nonzero.max():.2e}")
print(f"  Example feature IDs: {obs_ids[:4]} …")
print("""
  Feature IDs encode the LC-MS method in their prefix:
    C18n_ → C18-neg  (lipids, fatty acids, organic acids)
    C8p_  → C8-pos   (lipids, sphingolipids, acylcarnitines)
    HILn_ → HILIC-neg (nucleotides, sugars, polar metabolites)
    HILp_ → HILIC-pos (amino acids, polyamines, B-vitamins)
  Each feature also has a named metabolite annotation when it could be
  matched to a known compound — but only 0.7% are named; the rest are
  real, reproducible signals without a chemical identity yet.
""")

# ─────────────────────────────────────────────────────────────
# STEP 2 — REMOVE BLANK-METHOD FEATURES
# ─────────────────────────────────────────────────────────────
print("[STEP 2] Removing features with no LC-MS method annotation …")
print("""
  4 features in the database have an empty Method field.  These are
  database artefacts — they cannot be assigned to any of the four LC-MS
  platforms and have no interpretable chemical context.  Remove them.
""")
methods    = [m.get("Method", "") for m in obs_meta]
has_method = np.array([bool(str(meth).strip()) for meth in methods])
method_cnt = Counter([meth for meth in methods if str(meth).strip()])

print(f"  Features per method: {dict(method_cnt)}")
print(f"  Features with no method: {(~has_method).sum()} → removed")

mat      = mat[has_method, :]
obs_ids  = [obs_ids[i]  for i in range(len(obs_ids))  if has_method[i]]
obs_meta = [obs_meta[i] for i in range(len(obs_meta)) if has_method[i]]
print(f"  Remaining: {len(obs_ids):,} features")

# ─────────────────────────────────────────────────────────────
# STEP 3 — QC FILTER  (pooled-QC CV < 0.20)
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 3] QC filter — keeping features with pooled-QC CV < {CV_THRESHOLD} …")
print(f"""
  Each feature was measured in pooled QC samples injected periodically
  throughout the LC-MS run (aliquots of every sample mixed together).

  The Coefficient of Variation (CV) across those QC injections measures
  how reproducible a feature's measurement is:

      CV  =  standard deviation  /  mean

  Interpretation:
    CV < 0.20  →  high-quality measurement  (≤ 20% RSD, recommended threshold)
    CV < 0.30  →  acceptable
    CV ≥ 0.30  →  noisy or instrument-drift-affected — unreliable

  We use CV < {CV_THRESHOLD} (the stricter threshold) because noisy features
  artificially inflate MOFA2's noise variance and dilute the signal in
  the latent factors.

  Features without any CV data are also dropped — we cannot assess their
  reliability.
""")

cvs_raw = [m.get("Pooled QC sample CV", None) for m in obs_meta]
_cvs = []
for v in cvs_raw:
    try:
        _cvs.append(float(v))
    except (TypeError, ValueError):
        _cvs.append(np.nan)
cvs = np.array(_cvs)

has_cv  = ~np.isnan(cvs)
cv_mask = has_cv & (cvs < CV_THRESHOLD)

print(f"  Features with CV data:                {has_cv.sum():>8,}")
print(f"  Features CV < {CV_THRESHOLD} (high-quality):     {cv_mask.sum():>8,}  "
      f"({cv_mask.sum() / has_cv.sum() * 100:.1f}% of those with CV data)")
print(f"  Features dropped (no CV or CV ≥ {CV_THRESHOLD}): {(~cv_mask).sum():>8,}")

mat      = mat[cv_mask, :]
obs_ids  = [obs_ids[i]  for i, k in enumerate(cv_mask) if k]
obs_meta = [obs_meta[i] for i, k in enumerate(cv_mask) if k]
print(f"  After QC filter: {len(obs_ids):,} features")

# ─────────────────────────────────────────────────────────────
# STEP 4 — PREVALENCE FILTER  (≥ 20% of samples)
# ─────────────────────────────────────────────────────────────
min_samples_required = int(np.ceil(MIN_PREVALENCE * n_samples))
print(f"\n[STEP 4] Prevalence filter — features detected in ≥ {MIN_PREVALENCE*100:.0f}% "
      f"of samples (≥ {min_samples_required} / {n_samples}) …")
print(f"""
  A feature detected in only a handful of samples cannot anchor a latent
  factor — MOFA2 needs the feature to appear in enough samples to estimate
  a reliable weight.

  Unlike proteomics (96% sparse), metabolomics is only ~39% sparse, so
  most features are already broadly detected.  The 20% threshold mainly
  removes genuinely rare signals (e.g. metabolites unique to a single
  subject's diet or a very rare microbial pathway).
""")

n_detected = (mat > 0).sum(axis=1)
prev_mask  = n_detected >= min_samples_required

print(f"  Features passing prevalence: {prev_mask.sum():>8,}")
print(f"  Features dropped (too rare): {(~prev_mask).sum():>8,}")

mat      = mat[prev_mask, :]
obs_ids  = [obs_ids[i]  for i, k in enumerate(prev_mask) if k]
obs_meta = [obs_meta[i] for i, k in enumerate(prev_mask) if k]
print(f"  After prevalence filter: {len(obs_ids):,} features")

# ─────────────────────────────────────────────────────────────
# STEP 5 — TIC NORMALISATION  (between-sample)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] TIC (Total Ion Current) normalisation …")
sample_totals = mat.sum(axis=0)      # total detected intensity per sample
print(f"""
  Sample total intensities before normalisation:
    Minimum  : {sample_totals.min():.3e}
    Maximum  : {sample_totals.max():.3e}
    Ratio max/min : {sample_totals.max() / sample_totals.min():.0f}×

  This ~{sample_totals.max() / sample_totals.min():.0f}-fold difference is NOT biological — it reflects:
    • How much material was injected into the LC-MS instrument
    • Sample preparation efficiency (extraction yield)
    • Run-to-run instrument sensitivity drift

  TIC normalisation corrects this by scaling each sample so that all
  samples contribute the same total intensity:

      normalised[feature, sample] = raw[feature, sample]
                                    / sum(raw[:, sample])
                                    × median_total_across_samples

  The median total is used as the reference scale so that the corrected
  values stay in a similar numerical range to the raw data.
  Zeros (not-detected features) remain zero after normalisation and are
  handled as missing data in Step 7.
""")

median_total = np.median(sample_totals)
mat_tic      = mat / sample_totals[np.newaxis, :] * median_total

tic_after = mat_tic.sum(axis=0)
print(f"  Sample totals after TIC: min={tic_after.min():.3e}  max={tic_after.max():.3e}")
print(f"  (Residual variation reflects differences in feature detectability, not loading)")

# ─────────────────────────────────────────────────────────────
# STEP 6 — LOG10 TRANSFORM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Log10 transform (non-zero values only) …")
print("""
  Even after TIC normalisation, LC-MS intensities span many orders of
  magnitude.  Log10 transformation:

    1. Compresses the dynamic range so that low-abundance metabolites
       are not dominated by abundant ones in the latent factors
    2. Makes the distribution approximately Gaussian — required for
       MOFA2's standard Gaussian likelihood assumption
    3. Makes relative differences (fold changes) linear:
         log10(2× more abundant) = +0.30  regardless of baseline level

  We transform only non-zero (detected) values.  Zeros are left as 0
  and will be replaced with NaN in the next step — log10(0) is undefined
  and a detected feature with true zero abundance does not exist in LC-MS.
""")

mat_log      = mat_tic.copy()
nonzero_mask = mat_log > 0
mat_log[nonzero_mask] = np.log10(mat_log[nonzero_mask])
log_nonzero  = mat_log[nonzero_mask]
print(f"  Values transformed:  {nonzero_mask.sum():,}")
print(f"  Log10 range: {log_nonzero.min():.2f}  to  {log_nonzero.max():.2f}")

# ─────────────────────────────────────────────────────────────
# STEP 7 — REPLACE 0 → NaN
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Replacing 0 → NaN (not-detected = missing) …")
print("""
  A zero in the raw data means the LC-MS instrument did not detect
  that feature in that sample — the signal was below the limit of
  detection.  This does NOT mean the metabolite was absent; it may
  simply be below the detection threshold.

  In MOFA2 with Gaussian likelihood:
    NaN = truly missing → the model skips this entry when estimating
          factor scores and feature weights.  This is correct behaviour
          for a not-detected measurement.

    0   = an observed value of zero → MOFA2 would try to explain why
          this feature has zero abundance, treating it as real data.
          This would be wrong and would distort the latent factors.

  Converting 0 → NaN is therefore essential for honest modelling.
""")

n_zeros = np.sum(mat_log == 0)
mat_log[mat_log == 0] = np.nan
pct_nan = np.isnan(mat_log).sum() / mat_log.size * 100
print(f"  Zeros replaced with NaN: {n_zeros:,}")
print(f"  Total NaN fraction:      {pct_nan:.1f}%")

# ─────────────────────────────────────────────────────────────
# STEP 8 — VARIANCE FILTER  (top 5 000 by MAD)
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 8] Variance filter — keeping top {TOP_N_FEATURES:,} features by MAD …")
print(f"""
  After QC and prevalence filtering we have {len(obs_ids):,} features.
  Including all of them in MOFA2 would:
    1. Substantially increase training time
    2. Dilute the signal: low-variability features carry little
       information about latent biology and add to the noise floor

  We use Median Absolute Deviation (MAD) to rank features by variability:

      MAD = median( |xi − median(xi)| )

  MAD is preferred over standard deviation because it is robust to
  outlier samples (e.g. a single extreme measurement won't inflate it).
  Features with high MAD vary meaningfully across samples — these are
  exactly the features that MOFA2's latent factors will explain.

  The top {TOP_N_FEATURES:,} features by MAD is a standard practice before MOFA2
  and is consistent with typical multi-omics workflows (MOFA2 paper,
  Argelaguet et al. 2020).
""")

feature_medians = np.nanmedian(mat_log, axis=1, keepdims=True)
mad_vals        = np.nanmedian(np.abs(mat_log - feature_medians), axis=1)

top_idx         = np.argsort(mad_vals)[::-1][:TOP_N_FEATURES]
mat_final       = mat_log[top_idx, :]
obs_ids_final   = [obs_ids[i]  for i in top_idx]
obs_meta_final  = [obs_meta[i] for i in top_idx]

mad_cutoff = np.sort(mad_vals)[::-1][TOP_N_FEATURES - 1]
print(f"  MAD range (all {len(obs_ids):,} features): "
      f"{np.nanmin(mad_vals):.4f} – {np.nanmax(mad_vals):.4f}")
print(f"  MAD cutoff at rank {TOP_N_FEATURES:,}:          {mad_cutoff:.4f}")
print(f"  Features retained: {len(obs_ids_final):,}")

# Brief method breakdown of final feature set
methods_final = [obs_meta_final[i].get("Method","") for i in range(len(obs_meta_final))]
method_final_cnt = Counter(methods_final)
print(f"  Method breakdown in final set: {dict(method_final_cnt)}")

named_final = [obs_meta_final[i].get("Metabolite","") for i in range(len(obs_meta_final))]
n_named_final = sum(1 for n in named_final if n and n.strip() not in ("NA",""))
print(f"  Named metabolites in final set: {n_named_final} / {len(obs_ids_final)}")

# ─────────────────────────────────────────────────────────────
# STEP 9 — EXPORT
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 9] Exporting to {OUTFILE} …")
df_out = pd.DataFrame(mat_final, index=obs_ids_final, columns=samp_ids)
df_out.index.name = "feature"
df_out.to_csv(OUTFILE)

n_nan_out   = int(df_out.isna().sum().sum())
n_total_out = df_out.size
val_min     = float(df_out.min().min())
val_max     = float(df_out.max().max())
print(f"  Output shape:   {df_out.shape[0]:,} features × {df_out.shape[1]:,} samples")
print(f"  NaN (missing):  {n_nan_out:,}  ({n_nan_out / n_total_out * 100:.1f}%)")
print(f"  Value range:    {val_min:.2f} – {val_max:.2f}  (log10 TIC-normalised units)")
print(f"  Saved → {OUTFILE}")

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
n_after_method = n_features_raw - int((~has_method).sum())
n_after_cv     = int(cv_mask.sum())
n_after_prev   = int(prev_mask.sum())

print(f"""
{'─'*60}
SUMMARY
{'─'*60}
  Raw features:                       {n_features_raw:>10,}
  After blank-method removal:         {n_after_method:>10,}   (−{n_features_raw - n_after_method})
  After QC filter  (CV < {CV_THRESHOLD}):      {n_after_cv:>10,}   (−{n_after_method - n_after_cv:,})
  After prevalence filter (≥ {MIN_PREVALENCE*100:.0f}%):  {n_after_prev:>10,}   (−{n_after_cv - n_after_prev:,})
  After top-{TOP_N_FEATURES:,} MAD filter:          {len(obs_ids_final):>10,}   (−{n_after_prev - len(obs_ids_final):,})

  Samples:                            {n_samples:>10,}
  NaN rate in output:                 {n_nan_out / n_total_out * 100:>9.1f}%

  Transformations applied:
    ✓ Blank-method artefact removal
    ✓ QC filter  (CV < {CV_THRESHOLD} on pooled QC samples)
    ✓ Prevalence filter  (≥ {MIN_PREVALENCE*100:.0f}% of samples)
    ✓ TIC normalisation  (per-sample total → median total)
    ✓ Log10 transform
    ✓ 0 → NaN  (not-detected = missing, not zero)
    ✓ Top-{TOP_N_FEATURES:,} MAD variance filter
{'─'*60}
""")
