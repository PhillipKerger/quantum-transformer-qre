# Phase 9 normalization sensitivity and temperature sweep

Results are paired sampled-target means. F/S = Frobenius/spectral; first letter input, second letter weight. Temperatures are inverse multipliers of stock logits (t=0 mean; t=1 native). Norm-specific effective multipliers vary by layer/head/document.

| Model | N | Condition | NLL | NLL−A | TV to C | TV of attention to uniform | Mean effective t | Top-1 agreement with C |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| DistilGPT2 | 64 | tau_0 | 12.62449 | 7.91837 | 0 | 0 | 0 | 100.0% |
| DistilGPT2 | 64 | FF | 12.62450 | 7.91838 | 8.9145e-06 | 1.6736e-06 | 2.0173e-06 | 100.0% |
| DistilGPT2 | 64 | FS | 12.62445 | 7.91834 | 0.0001002 | 3.9344e-05 | 4.1045e-05 | 100.0% |
| DistilGPT2 | 64 | SF | 12.62453 | 7.91842 | 2.3192e-05 | 3.6373e-06 | 5.864e-06 | 100.0% |
| DistilGPT2 | 64 | SS | 12.62506 | 7.91894 | 0.0003297 | 7.7524e-05 | 0.00010326 | 100.0% |
| DistilGPT2 | 64 | tau_1 | 4.70611 | 0.00000 | 0.89222 | 0.70111 | 1 | 5.0% |
| DistilGPT2 | 256 | tau_0 | 13.10218 | 8.93863 | 0 | 0 | 0 | 100.0% |
| DistilGPT2 | 256 | FF | 13.10217 | 8.93863 | 4.7189e-06 | 7.7169e-07 | 4.7442e-07 | 100.0% |
| DistilGPT2 | 256 | FS | 13.10206 | 8.93851 | 4.6066e-05 | 1.7273e-05 | 9.7918e-06 | 100.0% |
| DistilGPT2 | 256 | SF | 13.10218 | 8.93863 | 1.2212e-05 | 2.0231e-06 | 1.7372e-06 | 100.0% |
| DistilGPT2 | 256 | SS | 13.10208 | 8.93853 | 0.00015103 | 4.1414e-05 | 3.0559e-05 | 100.0% |
| DistilGPT2 | 256 | tau_1 | 4.16355 | 0.00000 | 0.88295 | 0.76962 | 1 | 5.0% |
| DistilGPT2 | 512 | tau_0 | 11.52376 | 7.38833 | 0 | 0 | 0 | 100.0% |
| DistilGPT2 | 512 | FF | 11.52376 | 7.38833 | 5.192e-06 | 5.2393e-07 | 2.3183e-07 | 100.0% |
| DistilGPT2 | 512 | FS | 11.52374 | 7.38831 | 3.0408e-05 | 8.5268e-06 | 4.7815e-06 | 100.0% |
| DistilGPT2 | 512 | SF | 11.52376 | 7.38833 | 1.359e-05 | 1.6052e-06 | 1.0464e-06 | 100.0% |
| DistilGPT2 | 512 | SS | 11.52400 | 7.38857 | 0.00013127 | 2.9012e-05 | 1.8402e-05 | 100.0% |
| DistilGPT2 | 512 | tau_1 | 4.13543 | 0.00000 | 0.87061 | 0.80355 | 1 | 0.0% |
| GPT-2 Small | 64 | tau_0 | 10.07697 | 6.10222 | 0 | 0 | 0 | 100.0% |
| GPT-2 Small | 64 | FF | 10.07698 | 6.10222 | 3.74e-05 | 1.6084e-06 | 1.9349e-06 | 100.0% |
| GPT-2 Small | 64 | FS | 10.07671 | 6.10196 | 0.00036913 | 3.5707e-05 | 3.753e-05 | 100.0% |
| GPT-2 Small | 64 | SF | 10.07696 | 6.10220 | 6.0515e-05 | 2.9348e-06 | 4.2779e-06 | 100.0% |
| GPT-2 Small | 64 | SS | 10.07587 | 6.10111 | 0.00067483 | 5.9019e-05 | 7.3618e-05 | 100.0% |
| GPT-2 Small | 64 | tau_1 | 3.97475 | 0.00000 | 0.86218 | 0.72444 | 1 | 0.0% |
| GPT-2 Small | 256 | tau_0 | 11.22773 | 7.74223 | 0 | 0 | 0 | 100.0% |
| GPT-2 Small | 256 | FF | 11.22774 | 7.74223 | 1.0306e-05 | 7.4261e-07 | 4.1904e-07 | 100.0% |
| GPT-2 Small | 256 | FS | 11.22769 | 7.74218 | 4.7826e-05 | 1.5277e-05 | 8.216e-06 | 100.0% |
| GPT-2 Small | 256 | SF | 11.22774 | 7.74223 | 2.0385e-05 | 1.5857e-06 | 1.1439e-06 | 100.0% |
| GPT-2 Small | 256 | SS | 11.22767 | 7.74216 | 0.0001387 | 2.9923e-05 | 1.9432e-05 | 100.0% |
| GPT-2 Small | 256 | tau_1 | 3.48550 | 0.00000 | 0.88209 | 0.78479 | 1 | 0.0% |
| GPT-2 Small | 512 | tau_0 | 11.58696 | 7.98657 | 0 | 0 | 0 | 100.0% |
| GPT-2 Small | 512 | FF | 11.58697 | 7.98658 | 8.3786e-06 | 5.9842e-07 | 1.9863e-07 | 100.0% |
| GPT-2 Small | 512 | FS | 11.58700 | 7.98661 | 3.0142e-05 | 9.2952e-06 | 3.8945e-06 | 100.0% |
| GPT-2 Small | 512 | SF | 11.58700 | 7.98660 | 2.0277e-05 | 1.4361e-06 | 6.9416e-07 | 100.0% |
| GPT-2 Small | 512 | SS | 11.58716 | 7.98677 | 0.00014333 | 2.4382e-05 | 1.1717e-05 | 100.0% |
| GPT-2 Small | 512 | tau_1 | 3.60039 | 0.00000 | 0.89102 | 0.81269 | 1 | 0.0% |

## Temperature grid thresholds

Illustrative operating-point thresholds: mean ΔNLL≤0.1 nats from A and mean predictive TV≤0.01 from C. Not predeclared statistical equivalence margins.

| Model | N | First t with utility within 0.1 nats | TV(C) there | Last t with TV(C)≤0.01 | ΔNLL(A) there | Both at any grid point? |
|---|---:|---:|---:|---:|---:|---|
| DistilGPT2 | 64 | 0.8 | 0.8826 | 0.003 | 7.916 | no |
| DistilGPT2 | 256 | 0.8 | 0.8746 | 0.001 | 8.93 | no |
| DistilGPT2 | 512 | 0.8 | 0.8613 | 0.001 | 7.387 | no |
| GPT-2 Small | 64 | 1 | 0.8622 | 0.003 | 6.079 | no |
| GPT-2 Small | 256 | 1 | 0.8821 | 0.001 | 7.75 | no |
| GPT-2 Small | 512 | 1 | 0.891 | 0.001 | 8.003 | no |
