import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

df = pd.read_csv("HMP2_proteomics_2pep-pro_1p_FDR_5ppm.tsv", sep="\t", index_col=0)

top_sum  = df.sum(axis=1).nlargest(10)
top_mean = df.mean(axis=1).nlargest(10)
fewest_zeros = (df == 0).sum(axis=1).nsmallest(10)

# Shorten long protein IDs for readability
def short_label(s, n=30):
    return s if len(s) <= n else s[:n] + "…"

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("HMP2 Proteomics — Top 10 Proteins", fontsize=14, fontweight="bold")

colors = ["#4C72B0", "#DD8452", "#55A868"]

# --- Panel 1: Top sum ---
ax = axes[0]
labels = [short_label(l) for l in top_sum.index]
ax.barh(labels[::-1], top_sum.values[::-1], color=colors[0])
ax.set_title("Highest Total Abundance\n(sum across all samples)")
ax.set_xlabel("Sum")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.tick_params(axis="y", labelsize=8)

# --- Panel 2: Top mean ---
ax = axes[1]
labels = [short_label(l) for l in top_mean.index]
ax.barh(labels[::-1], top_mean.values[::-1], color=colors[1])
ax.set_title("Highest Mean Abundance\n(mean across all samples)")
ax.set_xlabel("Mean")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.tick_params(axis="y", labelsize=8)

# --- Panel 3: Fewest zeros ---
ax = axes[2]
labels = [short_label(l) for l in fewest_zeros.index]
ax.barh(labels[::-1], fewest_zeros.values[::-1], color=colors[2])
ax.set_title("Most Consistently Detected\n(fewest zero values across samples)")
ax.set_xlabel("Number of zeros")
ax.tick_params(axis="y", labelsize=8)

plt.tight_layout()
out = "proteomics_top10.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")

# ── Filtering analysis ─────────────────────────────────────────────────────────
n_samples = df.shape[1]
prevalence = (df > 0).mean(axis=1) * 100          # % samples where protein is detected
mean_all   = df.mean(axis=1)                       # mean across all samples (zeros included)
mean_nonzero = df.replace(0, float("nan")).mean(axis=1)  # mean among detected samples only

PREV_THRESH  = 30.0   # ≥30% of samples (middle of the 20–50% range)
ABUND_THRESH = 1.0    # min mean abundance (middle of the 0.5–5 range)

mask = (prevalence >= PREV_THRESH) & (mean_all >= ABUND_THRESH)
df_filtered = df.loc[mask]

fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
fig2.suptitle(
    f"HMP2 Proteomics — Prevalence & Abundance Filtering\n"
    f"(prevalence ≥ {PREV_THRESH:.0f}%  |  mean abundance ≥ {ABUND_THRESH})",
    fontsize=13, fontweight="bold"
)

# --- Panel A: Prevalence histogram ---
ax = axes2[0]
ax.hist(prevalence, bins=50, color="#4C72B0", edgecolor="white", linewidth=0.4)
ax.axvline(20,  color="orange", linestyle="--", linewidth=1.2, label="20% cutoff")
ax.axvline(50,  color="red",    linestyle="--", linewidth=1.2, label="50% cutoff")
ax.axvline(PREV_THRESH, color="black", linestyle="-", linewidth=1.5,
           label=f"Used: {PREV_THRESH:.0f}%")
ax.set_yscale("log")
ax.set_title("Protein Prevalence Distribution\n(% samples with detected signal)")
ax.set_xlabel("% of samples where protein is non-zero")
ax.set_ylabel("Number of proteins (log scale)")
ax.legend(fontsize=8)

# --- Panel B: Mean abundance vs prevalence scatter ---
ax = axes2[1]
# All proteins in grey
ax.scatter(mean_all, prevalence, s=4, alpha=0.3, color="grey", label="all proteins")
# Passing proteins highlighted
ax.scatter(mean_all[mask], prevalence[mask], s=8, alpha=0.6, color="#DD8452",
           label=f"pass filters (n={mask.sum():,})")
ax.axvline(ABUND_THRESH, color="black", linestyle="--", linewidth=1, alpha=0.7)
ax.axhline(PREV_THRESH,  color="black", linestyle="--", linewidth=1, alpha=0.7)
ax.set_title("Mean Abundance vs Prevalence\n(per protein)")
ax.set_xlabel("Mean abundance (all samples)")
ax.set_ylabel("Prevalence (% samples)")
ax.legend(fontsize=8, markerscale=2)

# --- Panel C: Top proteins passing both filters ---
ax = axes2[2]
top_filtered = mean_all[mask].nlargest(10)
labels = [short_label(l) for l in top_filtered.index]
ax.barh(labels[::-1], top_filtered.values[::-1], color="#55A868")
ax.set_title(f"Top 10 by Mean Abundance\n(after prevalence + abundance filter)")
ax.set_xlabel("Mean abundance")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.1f}"))
ax.tick_params(axis="y", labelsize=8)

plt.tight_layout()
out2 = "proteomics_filtering.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Saved: {out2}")
print(f"Proteins passing filters: {mask.sum():,} / {len(mask):,}")
