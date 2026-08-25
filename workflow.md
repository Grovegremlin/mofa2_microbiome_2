1. Prepare each layer → filter, normalise, log-transform
2. Align on shared sample IDs (not all layers will have all samples)
3. Feed into MOFA2 → train the model (choose ~10-15 factors)
4. Inspect: % variance explained per factor per layer
5. Correlate factor scores with metadata (diet, disease activity, etc.)
6. For significant factors → examine feature weights to identify drivers