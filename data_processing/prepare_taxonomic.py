"""
Prepare taxonomic_profiles.tsv for MOFA2
==========================================
Input:  taxonomic_profiles.tsv  (MetaPhlAn3 output — relative abundances,
                                  hierarchical, all taxonomic ranks mixed)
Output: taxonomic_profiles_mofa2.csv  (features × samples, CLR-transformed)

Steps (with printed explanation at each stage):
  1. Load & inspect raw data
  2. Filter to species-level rows only
  3. Shorten feature names to the species label
  4. Filter low-prevalence species (present in < 10% of samples)
  5. Add pseudocount (half the global minimum non-zero value)
  6. CLR (centred log-ratio) transform
  7. Export

The original file is never modified.
"""

import pandas as pd
import numpy as np

INFILE         = "taxonomic_profiles.tsv"
OUTFILE        = "taxonomic_profiles_mofa2.csv"
MIN_PREVALENCE = 0.10   # species must be non-zero in >= 10 % of samples

print("=" * 60)
print("  TAXONOMIC PROFILES — MOFA2 PREPARATION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading raw data …")
print("""
  The file starts with a MetaPhlAn comment line ('# Constructed from
  biom file') which we skip (skiprows=[0]).  The real header row is
  '# OTU ID  <sample1>  <sample2> …'; after loading we strip the
  leading '# ' from the index name.

  Values are RELATIVE ABUNDANCES (proportions 0 – 1).  The table is
  HIERARCHICAL — kingdom, phylum, class, order, family, genus, and
  species rows are all present in the same file.  Column sums are
  therefore ~7 (one contribution from each rank level), not 1.
""")

df = pd.read_csv(INFILE, sep="\t", index_col=0, skiprows=[0])
df.index.name = df.index.name.lstrip("# ") if df.index.name else df.index.name

# The biom-derived file includes a trailing 'taxonomy' column containing
# the full lineage string.  It is text, not a sample, so drop it.
if "taxonomy" in df.columns:
    df = df.drop(columns=["taxonomy"])
    print("  Dropped non-sample 'taxonomy' string column.")

print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]:,} samples")
print(f"  Example row labels:")
for r in df.index[:4]:
    print(f"    {r}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — FILTER TO SPECIES LEVEL
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Filtering to species-level rows only …")
print("""
  The full hierarchical path has the form:
    k__Bacteria|p__Firmicutes|c__Clostridia|o__Clostridiales|
    f__Lachnospiraceae|g__Roseburia|s__Roseburia_intestinalis

  Each '|' separates one rank.  A species-level row has exactly
  6 '|' characters (7 parts: k, p, c, o, f, g, s).

  Why species only?
    • Higher-rank rows (genus, family, …) are just sums of the species
      rows beneath them — including them would duplicate information
      and inflate apparent variance.
    • Species-level data carries the most biological specificity.
""")

mask_species = df.index.str.count(r"\|") == 6
species_df = df[mask_species].copy()

n_dropped = (~mask_species).sum()
print(f"  Species-level rows kept:   {len(species_df):,}")
print(f"  Higher-rank rows dropped:  {n_dropped:,}")

# ─────────────────────────────────────────────────────────────
# STEP 3 — SHORTEN FEATURE NAMES
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Shortening feature names to species label …")
print("""
  The full path 'k__Bacteria|…|s__Roseburia_intestinalis' is unwieldy
  as a feature label in plots and weight tables.  We extract just the
  terminal 's__xxx' component.

  The kingdom and phylum information is not lost — it is still embedded
  in the name and can be recovered from the original file if needed.
""")

species_df.index = species_df.index.str.split("|").str[-1]

# Guard against any duplicate short names (rare but possible)
n_dupes = species_df.index.duplicated().sum()
if n_dupes:
    print(f"  WARNING: {n_dupes} duplicate short names detected — keeping first occurrence.")
    species_df = species_df[~species_df.index.duplicated(keep="first")]

print(f"  Example labels after shortening:")
for r in species_df.index[:5]:
    print(f"    {r}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — PREVALENCE FILTER
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Filtering low-prevalence species …")
print(f"""
  We keep only species that are non-zero in at least
  {MIN_PREVALENCE:.0%} of samples ({int(MIN_PREVALENCE * species_df.shape[1])} / {species_df.shape[1]} samples).

  Why?
    • Very rare species (present in 1–2 samples) are almost entirely
      zeros.  MOFA2 cannot extract a latent factor from a feature that
      is flat in 95 %+ of samples — they add noise, not signal.
    • The prevalence threshold also reduces the feature matrix to a
      more tractable size, which speeds up model training.
""")

prevalence = (species_df > 0).mean(axis=1)  # fraction of samples where > 0
mask_prevalent = prevalence >= MIN_PREVALENCE
species_df = species_df[mask_prevalent].copy()

print(f"  Species passing prevalence filter: {len(species_df):,}")
print(f"  Species removed (too rare):        {(~mask_prevalent).sum():,}")
print(f"  Sparsity after filter: {(species_df == 0).sum().sum() / species_df.size:.1%}")

# ─────────────────────────────────────────────────────────────
# STEP 5 — PSEUDOCOUNT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Adding pseudocount to handle zeros before log …")
print("""
  CLR requires taking the natural log of every value.  log(0) is
  undefined, so zeros must be replaced first.

  Strategy: multiplicative replacement
    • Find the smallest non-zero value across the entire filtered matrix.
    • Use half of that as the pseudocount.

  This is a conservative choice — the pseudocount is smaller than any
  real observed value, so it clearly marks 'detected at trace level'
  rather than inflating absence to presence.

  Alternative (not used here): zeros can also be left as NaN so MOFA2
  treats them as missing.  That would be appropriate for proteomics-
  style presence/absence, but for metagenomics a small pseudocount is
  standard practice (see e.g. Aitchison 1986; Quinn et al. 2018).
""")

min_nonzero = species_df.values[species_df.values > 0].min()
pseudocount = min_nonzero / 2.0

print(f"  Global minimum non-zero value: {min_nonzero:.2e}")
print(f"  Pseudocount used:              {pseudocount:.2e}")

# Replace zeros
species_pseudo = species_df.copy()
species_pseudo[species_pseudo == 0] = pseudocount

# ─────────────────────────────────────────────────────────────
# STEP 6 — CLR TRANSFORM
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Applying CLR (centred log-ratio) transform …")
print("""
  Relative abundances are COMPOSITIONAL data — they sum to 1, so the
  features are not independent.  Increasing one species' proportion
  mathematically forces others to decrease.  This 'closure' creates
  spurious negative correlations if you just log-transform and proceed.

  The CLR transform breaks this constraint:

    CLR(x_i) = ln(x_i) − (1/D) * Σ ln(x_j)   for j = 1 … D features

  In plain terms: take the log of each value, then subtract the mean
  of all logged values within that sample.  This centres each sample
  around zero and removes the compositional constraint.

  After CLR:
    • Values are approximately Gaussian  →  suitable for MOFA2's
      default Gaussian likelihood.
    • The data is no longer compositional — correlations between
      features are now interpretable.
    • The transform is applied per-sample (column-wise), so each
      sample is centred independently.
""")

log_data = np.log(species_pseudo.values)          # natural log of all values
clr_data = log_data - log_data.mean(axis=0)       # subtract per-sample mean (axis=0 = across features for each sample)

clr_df = pd.DataFrame(clr_data,
                      index=species_pseudo.index,
                      columns=species_pseudo.columns)

print(f"  CLR value range:  min={clr_df.values.min():.3f}  max={clr_df.values.max():.3f}")
print(f"  Per-sample column mean (should be ~0): {clr_df.mean(axis=0).mean():.6f}")

# ─────────────────────────────────────────────────────────────
# STEP 7 — EXPORT
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 7] Exporting to '{OUTFILE}' …")
print(f"""
  Format: features (rows) × samples (columns) — consistent with
  genefamilies_mofa2.csv, proteomics_mofa2.csv, serology_mofa2.csv.
  Index name: 'OTU ID' (species short label, e.g. 's__Ruminococcus_gnavus')
  No NaN values (all zeros replaced by pseudocount before CLR).
""")

clr_df.to_csv(OUTFILE)

print(f"  Saved: {clr_df.shape[0]:,} features × {clr_df.shape[1]:,} samples")
print()
print("=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Input:   {df.shape[0]:,} rows × {df.shape[1]:,} samples")
print(f"  Output:  {clr_df.shape[0]:,} features × {clr_df.shape[1]:,} samples")
print(f"  Transform: CLR (pseudocount = {pseudocount:.2e})")
print(f"  Output file: {OUTFILE}")
print()
print("  Note on sample overlap with other layers:")
print("  The sample IDs here use the HMP2 'CSM...' format, which")
print("  matches genefamilies_mofa2.csv.  Proteomics uses 'PSM...'")
print("  and serology uses numeric IDs — MOFA2 will align on")
print("  the intersection of shared sample IDs per layer.")
print("=" * 60)
