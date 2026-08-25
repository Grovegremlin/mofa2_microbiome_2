# MOFA2 Microbiome Project Notes

This project involved looking at a Inflammatory Bowel Disease Multi'omics Database. And then using a multiomics machine learning tool to find key features across a few data types.

## Environment Setup

1. Created virtualenv: `pyenv virtualenv 3.11.13 mofa2_microbiome`
2. If you install new CLI tools in this (or any) virtualenv in the future, run `pyenv rehash` afterward to make them available.

---

## Data Sources

> https://ibdmdb.org/results 

| File | Description |
|------|-------------|
| `genefamilies.tsv` | Gene families (RPK) |
| `hmp2_metadata_2018-08-20.csv` | Sample/subject metadata breakdown |
| `HMP2_proteomics_2pep-pro_1p_FDR_5ppm.tsv` | Proteomics (strict filtering) |
| `hmp2_serology_Compiled_ELISA_Data.tsv` | Serology ELISA data |
| `taxonomic_profiles.tsv` | Taxonomic profiles (relative proportions) |
| `HMP2_metabolomics_w_metadata.biom` | Metabolomics (BIOM format) |

---

## Hypotheses

- **Dietary hypothesis:** Are the dietary questionnaires accurate/significant? Does diet statistically influence the microbiome and clinical outcomes?
- **Proteomics hypothesis:** Analyse the proteomics data for meaningful signals.

---

## 1. Taxonomic Profiles (Metagenomics)

In `taxonomic_profiles.tsv`, the numbers indicate the proportion at each hierarchical taxonomic rank. For kingdom, `k__Bacteria` is generally ~100% of the counts.

### Alpha Diversity

Shannon diversity index across all samples — used to assess sample-level richness before filtering.

![Alpha Diversity per Sample](plot_alpha_diversity.png)

---

## 2. Proteomics

- Data type: **protein-level spectral counts** from mass spectrometry ([reference video](https://www.youtube.com/watch?v=D77pACc0uF8))
- Downloaded the stricter combination: `2pep-pro + 1p_FDR` — cleaner, higher-confidence protein features → less noise for MOFA2.
- Quantities are **semi-quantitative**: different proteins ionise with different efficiencies; longer/more detectable proteins tend to yield more peptides.
- Many zeros are present — a known problem for MOFA2, as zeros generally indicate no evidence of protein existence.

### Top 10 Proteins

`Contaminants` are not biologically significant. Many top proteins are **housekeeping proteins**, also of limited analytical interest.

![HMP2 Proteomics — Top 10 Proteins](proteomics_top10.png)

### Prevalence & Abundance Filtering

Filtering applied: prevalence ≥ 30% of samples AND mean abundance ≥ 1.0. 304 proteins pass.

![HMP2 Proteomics — Prevalence & Abundance Filtering](proteomics_filtering.png)

---

## 3. Gene Families (Metagenomics)

The numbers refer to **RPK (Reads Per Kilobase)** — how much of the microbial DNA in the sample matches a given gene family, adjusted for gene length.

- DNA-based detection tells you the organism was present (or its DNA was), but not necessarily whether it was alive/active at sampling.
- RPK is computed as: `reads mapping to gene ÷ gene length (kb)`

![Transcript Data Explanation](transcript_data_explanation.png)

### Gene Families — Processing & Normalisation QC

Full pipeline: Raw RPK → CPM normalisation (to correct for sequencing depth variation) → log₁₀(CPM + 1) transform for MOFA2 input. Feature prevalence filter applied at 10% of samples.

![Genefamilies Processing QC](genefamilies_processing_qc.png)

### Sample Coverage

Only ~82 of 1,917 master samples have genefamilies data (4.3% coverage). See the data join below.

![Data Join — Genefamilies](data_join_genefamiliies.png)

---

## 4. Metabolomics

Metabolites measured include: sugars, amino acids, lipids, nucleotides, organic acids, secondary metabolites, etc.

- Intensity is proportional to molecular abundance in the sample but is **NOT** an absolute concentration because:
  - Different molecules ionise with different efficiencies
  - Suppression/enhancement effects vary by matrix
  - Values are therefore **relative (semi-quantitative)**

### Metabolomics Overview & Data QC

Features per LC-MS method, annotation status (only ~0.7% of features are named metabolites), QC reproducibility (CV), intensity distribution, detection breadth per sample, and top 15 named metabolites by mean intensity.

![HMP2 Untargeted Metabolomics — Overview](metabolomics_overview.png)

### Metabolomics QC — Additional Screenshot

![QC for Metabolomics](QC_for_metabolomics.png)

---

## 5. Serology

Prepared from `hmp2_serology_Compiled_ELISA_Data.tsv` → `serology_mofa2.csv`.

---

## Layer Summary & Data Preparation

| # | Raw File | MOFA2 Input | Notes |
|---|----------|-------------|-------|
| 1 | `genefamilies.tsv` | `genefamilies_mofa2.csv` | RPK → CPM → log transform |
| 2 | `HMP2_proteomics_2pep-pro_1p_FDR_5ppm.tsv` | `proteomics_mofa2.csv` | Prevalence + abundance filtered |
| 3 | `hmp2_serology_Compiled_ELISA_Data.tsv` | `serology_mofa2.csv` | Prepared |
| 4 | `taxonomic_profiles.tsv` | `taxonomic_profiles_mofa2.csv` | Prepared |
| 5 | `HMP2_metabolomics_w_metadata.biom` | `metabolomics_mofa2.csv` | Prepared |

---

## Sample Alignment & Layer Exclusions

After aligning on shared sample IDs:

| Layer | Samples covered | % of master |
|-------|----------------|-------------|
| taxonomic | 1,638 / 1,917 | 85.4% |
| metabolomics | 546 / 1,917 | 28.5% |
| proteomics | 450 / 1,917 | 23.5% |
| genefamilies | 82 / 1,917 | 4.3% |

**Excluded layers:**
- **Genefamilies** — no overlap with samples from other layers
- **Serology** — mismatches in sample collection timing

**Final three layers used in MOFA2:** Taxonomic (Metagenomics), Proteomics, Metabolomics.

---

## MOFA2 — Key Concepts

> See also: [mofa_notes_1.md](mofa_notes_1.md)

- **Samples** — the individual participants
- **Views** — the three types of measurement per participant:
  - Proteomics → proteins
  - Taxonomic → microbes
  - Metabolomics → small molecules (metabolites)
- **Features** — the individual things measured within each view
- **Factors** — latent patterns the model discovers (groups of co-varying features)
- **Latent factors** — hidden, unobserved variables inferred from measurable data

---

## MOFA2 Outputs

### 1. Variance Explained per Factor per View

R² heatmap showing how much variance each factor explains in each omics layer.

![Variance Explained](variance_explained.png)

### 2. Factor Scatter — Factor 1 vs Factor 2

Coloured by diagnosis.

![Factor Scatter](factor_scatter.png)

### 3. Factor–Metadata Correlations

Spearman r between inferred factors and clinical metadata variables.

![Factor–Metadata Correlations](factor_metadata_corr.png)

### 4. Top Weights per Factor

Top weighted features per view for each of the top 3 factors.

![Top Weights — Factor 1](top_weights_factor1.png)

![Top Weights — Factor 2](top_weights_factor2.png)

![Top Weights — Factor 3](top_weights_factor3.png)
