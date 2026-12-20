# Phase 9 normalization sensitivity and temperature sweep

Results are paired sampled-target means. F/S = Frobenius/spectral; first letter input, second letter weight. Temperatures are inverse multipliers of stock logits (t=0 mean; t=1 native). Norm-specific effective multipliers vary by layer/head/document.

| Model | N | Condition | NLL | NLL−A | TV to C | TV of attention to uniform | Mean effective t | Top-1 agreement with C |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| DistilGPT2 | 256 | tau_0 | 13.10218 | 8.93863 | 0 | 0 | 0 | 100.0% |
| DistilGPT2 | 256 | FF | 13.10217 | 8.93863 | 4.7189e-06 | 7.7169e-07 | 4.7442e-07 | 100.0% |
| DistilGPT2 | 256 | FS | 13.10206 | 8.93851 | 4.6066e-05 | 1.7273e-05 | 9.7918e-06 | 100.0% |
| DistilGPT2 | 256 | SF | 13.10218 | 8.93863 | 1.2212e-05 | 2.0231e-06 | 1.7372e-06 | 100.0% |
| DistilGPT2 | 256 | SS | 13.10208 | 8.93853 | 0.00015103 | 4.1414e-05 | 3.0559e-05 | 100.0% |
| DistilGPT2 | 256 | tau_1 | 4.16355 | 0.00000 | 0.88295 | 0.76962 | 1 | 5.0% |
| GPT-2 Small | 256 | tau_0 | 11.22773 | 7.74223 | 0 | 0 | 0 | 100.0% |
| GPT-2 Small | 256 | FF | 11.22774 | 7.74223 | 1.0306e-05 | 7.4261e-07 | 4.1904e-07 | 100.0% |
| GPT-2 Small | 256 | FS | 11.22769 | 7.74218 | 4.7826e-05 | 1.5277e-05 | 8.216e-06 | 100.0% |
| GPT-2 Small | 256 | SF | 11.22774 | 7.74223 | 2.0385e-05 | 1.5857e-06 | 1.1439e-06 | 100.0% |
| GPT-2 Small | 256 | SS | 11.22767 | 7.74216 | 0.0001387 | 2.9923e-05 | 1.9432e-05 | 100.0% |
| GPT-2 Small | 256 | tau_1 | 3.48550 | 0.00000 | 0.88209 | 0.78479 | 1 | 0.0% |

## Temperature grid thresholds

Illustrative operating-point thresholds: mean ΔNLL≤0.1 nats from A and mean predictive TV≤0.01 from C. Not predeclared statistical equivalence margins.

| Model | N | First t with utility within 0.1 nats | TV(C) there | Last t with TV(C)≤0.01 | ΔNLL(A) there | Both at any grid point? |
|---|---:|---:|---:|---:|---:|---|
| DistilGPT2 | 256 | 0.75 | 0.8713 | 0.00225 | 8.92 | no |
| GPT-2 Small | 256 | 0.85 | 0.8782 | 0.002 | 7.758 | no |
