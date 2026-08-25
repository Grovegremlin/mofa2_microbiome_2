"""
Microbiome data exploration & visualisation
============================================
Data: taxonomic_profiles.tsv  (converted from .biom)

Sections:
  1. Load & inspect
  2. Parse taxonomy strings
  3. Filter + relative abundance + genus aggregation
  4. Visualisations  (bar, heatmap, alpha diversity, per-sample stacked bar)
  5. MOFA2-ready export
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT
# ─────────────────────────────────────────────
# The biom-converted TSV has a comment line starting with '#'
df = pd.read_csv(
    "taxonomic_profiles.tsv",
    sep="\t",
    index_col=0,
    skiprows=1,     # skip '# Constructed from biom file' but keep the '#OTU ID' header
)

# The last column should be 'taxonomy'
taxonomy_col = df.columns[-1]
tax_df  = df[[taxonomy_col]].copy()
count_df = df.drop(columns=[taxonomy_col])

# Convert to numeric (counts are sometimes read as object)
count_df = count_df.apply(pd.to_numeric, errors="coerce").fillna(0)

print("=== Raw count matrix ===")
print(f"Features (OTUs): {count_df.shape[0]}  |  Samples: {count_df.shape[1]}")
print(count_df.head())

# Quick summary stats per sample (useful sanity-check)
sample_totals = count_df.sum(axis=0)
print("\n=== Reads per sample (first 5) ===")
print(sample_totals.head())
print(f"Min: {sample_totals.min():.0f}  Max: {sample_totals.max():.0f}  Mean: {sample_totals.mean():.0f}")


# ─────────────────────────────────────────────
# 2. PARSE TAXONOMY STRINGS
# ─────────────────────────────────────────────
LEVELS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]

def parse_taxonomy(tax_string: str) -> dict:
    """Split 'k__Bacteria;p__Firmicutes;...' into a dict keyed by level."""
    parts = str(tax_string).split(";")
    parsed = {}
    for i, level in enumerate(LEVELS):
        if i < len(parts):
            # strip the prefix (k__, p__, etc.) and whitespace
            parsed[level] = parts[i].split("__")[-1].strip()
        else:
            parsed[level] = "Unknown"
    return parsed

tax_parsed = pd.DataFrame(
    tax_df[taxonomy_col].apply(parse_taxonomy).tolist(),
    index=tax_df.index,
)

print("\n=== Parsed taxonomy (first 5 rows) ===")
print(tax_parsed.head())


# ─────────────────────────────────────────────
# 3. FILTER  →  RELATIVE ABUNDANCE  →  GENUS AGGREGATION
# ─────────────────────────────────────────────
# Keep only taxa present in at least 10 % of samples
min_prevalence = 0.10 * count_df.shape[1]
filtered = count_df[(count_df > 0).sum(axis=1) >= min_prevalence]
print(f"\nAfter prevalence filter: {filtered.shape[0]} features remain")

# Relative abundance (% of total reads per sample)
rel_abund = filtered.div(filtered.sum(axis=0), axis=1) * 100

# Attach genus labels and aggregate
genus_df = rel_abund.copy()
genus_df["Genus"] = tax_parsed.loc[filtered.index, "Genus"]

# Replace empty / unknown genera with a placeholder so they don't vanish
genus_df["Genus"] = genus_df["Genus"].replace({"": "Unknown", "nan": "Unknown"})

genus_agg = genus_df.groupby("Genus").sum()
print(f"Genus-aggregated matrix: {genus_agg.shape[0]} genera × {genus_agg.shape[1]} samples")


# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────

top_n = 10
top_genera = genus_agg.mean(axis=1).nlargest(top_n).index


# --- 4a. Mean relative abundance bar chart ---
fig, ax = plt.subplots(figsize=(10, 5))
genus_agg.loc[top_genera].mean(axis=1).sort_values().plot(kind="barh", ax=ax, color="steelblue")
ax.set_xlabel("Mean Relative Abundance (%)")
ax.set_title(f"Top {top_n} Genera — Mean Across All Samples")
plt.tight_layout()
plt.savefig("plot_mean_abundance.png", dpi=150)
plt.show()
print("Saved: plot_mean_abundance.png")


# --- 4b. Stacked bar — top genera per sample (first 20 samples for readability) ---
samples_subset = genus_agg.columns[:20]
fig, ax = plt.subplots(figsize=(14, 6))
genus_agg.loc[top_genera, samples_subset].T.plot(
    kind="bar", stacked=True, ax=ax, colormap="tab10"
)
ax.set_ylabel("Relative Abundance (%)")
ax.set_title(f"Top {top_n} Genera — First 20 Samples (stacked)")
ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1), fontsize=8)
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.tight_layout()
plt.savefig("plot_stacked_bar.png", dpi=150)
plt.show()
print("Saved: plot_stacked_bar.png")

# Cumulative abundance curve — how many genera cover 80%/95% of reads?
cumulative = genus_agg.mean(axis=1).sort_values(ascending=False).cumsum()
cumulative_pct = cumulative / cumulative.max() * 100

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, len(cumulative_pct) + 1), cumulative_pct.values)
ax.axhline(80, color="orange", linestyle="--", label="80%")
ax.axhline(95, color="red", linestyle="--", label="95%")
ax.set_xlabel("Number of Genera (ranked by abundance)")
ax.set_ylabel("Cumulative Relative Abundance (%)")
ax.set_title("How many genera dominate the community?")
ax.legend()
plt.tight_layout()
plt.savefig("plot_cumulative_abundance.png", dpi=150)
plt.show()


# --- 4c. Clustered heatmap ---
# Z-score across samples so colour reflects relative enrichment
from scipy.stats import zscore

# Apply zscore on the raw numpy array (row-wise = across samples)
_mat = genus_agg.loc[top_genera].values.astype(float)
_zscored = zscore(_mat, axis=1)
# Rows with zero variance produce NaN → replace with 0 so clustering works
_zscored = np.nan_to_num(_zscored, nan=0.0)
heatmap_data = pd.DataFrame(_zscored, index=top_genera, columns=genus_agg.columns)

if len(heatmap_data) < 2:
    print(f"Skipping clustermap: only {len(heatmap_data)} genus row(s) — need at least 2 to cluster.")
else:
    g = sns.clustermap(
        heatmap_data,
        cmap="vlag",
        figsize=(14, 6),
        yticklabels=True,
        xticklabels=False,   # too many samples to label
        cbar_kws={"label": "Z-score"},
    )
    g.fig.suptitle(f"Clustered Heatmap — Top {top_n} Genera (z-scored)", y=1.02)
    plt.savefig("plot_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: plot_heatmap.png")


# --- 4d. Alpha diversity — Shannon index per sample ---
def shannon(counts: pd.Series) -> float:
    """Shannon entropy H = -sum(p * log(p)), ignoring zeros."""
    props = counts / counts.sum()
    props = props[props > 0]
    return -np.sum(props * np.log(props))

alpha_div = filtered.apply(shannon, axis=0)

fig, ax = plt.subplots(figsize=(10, 4))
alpha_div.sort_values().plot(kind="bar", ax=ax, color="teal", width=0.8)
ax.set_ylabel("Shannon Diversity Index")
ax.set_title("Alpha Diversity per Sample")
ax.set_xticks([])          # sample names too dense; remove x-ticks
ax.set_xlabel("Samples (sorted by diversity)")
plt.tight_layout()
plt.savefig("plot_alpha_diversity.png", dpi=150)
plt.show()
print("Saved: plot_alpha_diversity.png")

print(f"\nAlpha diversity — mean: {alpha_div.mean():.3f}  std: {alpha_div.std():.3f}")


# ─────────────────────────────────────────────
# 5. MOFA2-READY EXPORT
# ─────────────────────────────────────────────
# MOFA2 expects features × samples, log-transformed, with no NaN
mofa_input = np.log1p(genus_agg)   # log(x+1) to handle zeros

mofa_input.to_csv("mofa2_microbiome_input.csv")
print("\nMOFA2 input saved → mofa2_microbiome_input.csv")
print(f"Shape: {mofa_input.shape[0]} genera × {mofa_input.shape[1]} samples")
print(mofa_input.head())
