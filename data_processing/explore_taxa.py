import pandas as pd
import numpy as np

df = pd.read_csv('taxonomic_profiles.tsv', sep='\t', index_col=0, skiprows=[0])
# The header row has '# OTU ID' as first column name; strip the leading '# '
df.index.name = df.index.name.lstrip('# ') if df.index.name else df.index.name
print('Shape:', df.shape)
print()
print('Index name:', df.index.name)
print('First 5 index values:')
for v in df.index[:5]:
    print(' ', v)
print()
print('First 5 column names:')
print(df.columns[:5].tolist())
print()

# Count taxonomic levels
levels = {'k': 0, 'p': 0, 'c': 0, 'o': 0, 'f': 0, 'g': 0, 's': 0}
for idx in df.index:
    s = str(idx)
    for lvl in levels:
        if ('|' + lvl + '__') in s or s.startswith(lvl + '__'):
            levels[lvl] += 1
print('Count per level:')
for k, v in levels.items():
    print(f'  {k}__: {v}')
print()

sparsity = float((df == 0).sum().sum()) / float(df.size)
print(f'Sparsity: {sparsity:.2%}')
print()
vals = df.values.flatten()
nonzero = vals[vals > 0]
print(f'Non-zero values: {len(nonzero)}')
print(f'  min={nonzero.min():.8f}, max={nonzero.max():.4f}, mean={nonzero.mean():.6f}')
print()

# Check if rows sum to ~1 (relative abundances) per sample
# Rows = taxa, columns = samples; check column sums
col_sums = df.sum(axis=0)
print('Column (sample) sums - first 5 (should reflect hierarchical proportions, not sum to 1):')
print(col_sums[:5])
print()
# Check species-level rows only
s_rows = df[[idx for idx in df.index if str(idx).count('|') == 6 or (str(idx).count('|') == 5 and 's__' in str(idx))]]
print('Species-level rows (s__):', s_rows.shape[0])
s_col_sums = s_rows.sum(axis=0)
print('Species-level col sums (first 5):')
print(s_col_sums[:5])
