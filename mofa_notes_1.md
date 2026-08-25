### What MOFA2 Is (and Isn't)

**MOFA2 is not a predictive model in the machine-learning sense.** It won't tell you "this patient will develop X". It is a **multi-omics dimensionality reduction** tool — it finds hidden structure shared across your data layers simultaneously. Think of it as PCA, but done across all 5 omics at once rather than one at a time.

---

## How It Works

You have this situation — 5 data layers, all measuring the same samples:

```
Samples (patients)
      │
      ├── Metagenomics (taxa)       → who is there
      ├── Metagenomics (genes)      → what functions are present
      ├── Proteomics                → what is being expressed
      ├── Metabolomics              → what metabolic products exist
      └── Serology                  → immune response state
```

Each layer has many features (hundreds to tens of thousands) but they all share the same samples. MOFA2 compresses all of this into a small number of **Factors** (e.g. Factor 1, Factor 2 … Factor 10).

Each Factor is a hidden axis of variation. Mathematically:

$$\text{Data}_{\text{layer}} \approx \mathbf{Z} \cdot \mathbf{W}_{\text{layer}}^T$$

Where:
- $\mathbf{Z}$ = the **factor scores** — one score per sample per factor (shared across all layers)
- $\mathbf{W}$ = the **weights/loadings** — which features in each layer drive that factor

---

## What a "Factor" Actually Means

A factor is a latent (unobserved) biological signal that shows up simultaneously across multiple layers. For example:

- **Factor 1** might explain 30% of variance → you look at its top-weighted features in each layer and find: *high Bacteroides* + *low bile acid metabolites* + *low antimicrobial proteins* → this factor represents a bile acid metabolism axis driven by specific bacteria
- **Factor 2** might correlate strongly with your dietary metadata → dietary fat intake is associated with shifts in lipid metabolites AND specific taxa AND certain immune markers

The key insight: **a factor only becomes interesting when it shows signal in multiple layers at once** — that's cross-omics co-variation, which is far more biologically meaningful than any single layer alone.

---

## What You Can Actually Do With It

| Goal | How |
|---|---|
| Find disease-associated patterns | Correlate factor scores with IBD diagnosis / flare status from your metadata |
| Test dietary hypothesis | Correlate factor scores with dietary questions in metadata |
| Identify driver features | Look at top-weighted genes/taxa/metabolites per factor |
| Find cross-layer relationships | e.g. "which bacteria drive which metabolites" via shared factor weights |
| Cluster patients | Group samples by their factor score profiles |

---

## The Workflow for Your Data

```
1. Prepare each layer → filter, normalise, log-transform
2. Align on shared sample IDs (not all layers will have all samples)
3. Feed into MOFA2 → train the model (choose ~10-15 factors)
4. Inspect: % variance explained per factor per layer
5. Correlate factor scores with metadata (diet, disease activity, etc.)
6. For significant factors → examine feature weights to identify drivers
```

---

## Important Limitations

- **It is unsupervised** — it finds structure in the data, it doesn't learn from labels. You interpret what the factors mean afterward.
- **Not a classifier** — you can't feed it a new patient and get a diagnosis.
- **Sample overlap matters** — your layers likely have different sample counts. MOFA2 handles missing samples but the overlapping set drives the model.
- **Factors explain correlation, not causation** — a metabolite and a taxon loading on the same factor are co-varying, not necessarily causally linked.

The mofa2_microbiome_input.csv you already have (genus-level metagenomics) is a good starting point — the next step is building the equivalent input matrices for the other layers at matching sample IDs, then feeding all layers in together.