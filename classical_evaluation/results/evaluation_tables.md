# Controlled A/B/C evaluation — generated results

Seed 20261219; 6 paired random-model replicates, 3 layers, d=32, both causal and full masks; 128 paired retrieval episodes per length per condition. Synthetic only.

## Random multilayer diagnostic (final layer, causal)

| N | A TV vs uniform (same B input) | B TV | B/C fixed attention L2 | B/C rollout hidden L2 | A/B rollout hidden L2 | B/C predictive TV | A/B predictive TV | B/C argmax agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.09366 | 0.0001035 | 4.962e-05 | 9.374e-05 | 0.08514 | 2.045e-05 | 0.01906 | 100.00% |
| 64 | 0.1117 | 3.066e-05 | 1.157e-05 | 1.972e-05 | 0.07296 | 3.643e-06 | 0.0136 | 100.00% |
| 256 | 0.1165 | 8.004e-06 | 2.671e-06 | 4.413e-06 | 0.06557 | 7.06e-07 | 0.01069 | 100.00% |
| 1024 | 0.1172 | 2.013e-06 | 6.272e-07 | 1.029e-06 | 0.06117 | 1.547e-07 | 0.009393 | 100.00% |

## Normalization and certificate checks (all random-model layers/masks)

- Fixed-input certified fraction (minimum across configurations): 100.00%.
- Smallest B centered norm: first LN 0.844027; second LN 0.841621.
- Largest B/C rollout hidden L2 across all runs: 0.000322161.

## Labeled associative-retrieval stress task (hand-designed; not a language model)

| N | Opposite distractor probability | A accuracy | B accuracy | C accuracy | A NLL | B NLL | C NLL | B/C predictive TV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 50% | 100.0% | 50.8% | 50.8% | 0.0204 | 0.9704 | 0.9727 | 0.0005854 |
| 16 | 75% | 100.0% | 3.9% | 3.9% | 0.0204 | 3.1782 | 3.1842 | 0.0003546 |
| 64 | 50% | 100.0% | 60.9% | 60.9% | 0.0204 | 0.6918 | 0.6919 | 4.718e-05 |
| 64 | 75% | 100.0% | 0.0% | 0.0% | 0.0204 | 3.6673 | 3.6678 | 1.304e-05 |
| 256 | 50% | 100.0% | 53.9% | 53.9% | 0.0204 | 0.7195 | 0.7195 | 3.577e-06 |
| 256 | 75% | 100.0% | 0.0% | 0.0% | 0.0204 | 3.8449 | 3.8449 | 6.092e-07 |
| 1024 | 50% | 100.0% | 53.1% | 53.1% | 0.0204 | 0.6893 | 0.6893 | 2.336e-07 |
| 1024 | 75% | 100.0% | 0.0% | 0.0% | 0.0204 | 3.8930 | 3.8930 | 3.521e-08 |
| 2048 | 50% | 100.0% | 50.8% | 50.8% | 0.0204 | 0.6923 | 0.6923 | 5.89e-08 |
| 2048 | 75% | 100.0% | 0.0% | 0.0% | 0.0204 | 3.8898 | 3.8898 | 8.776e-09 |

NLL is binary retrieval-label log loss, not LM perplexity. A/B/C share all matrices and inputs; the deliberately favorable-to-content retrieval task is a counterexample to treating the scaled model as an equivalent substitute for standard attention. In random models, argmax agreement has no real-world accuracy interpretation.
