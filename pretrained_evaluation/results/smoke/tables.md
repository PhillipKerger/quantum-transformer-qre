# Pretrained frozen-checkpoint intervention: pilot results

Perplexity below is exp(mean NLL on one paired held-out target per sampled document), **not** full-corpus WikiText perplexity. Headwise Frobenius scaling unless specified in run metadata.

| N | Docs | A NLL | B NLL | C NLL | A sampled PPL | B sampled PPL | C sampled PPL | B−A NLL | C−B NLL | A/B predictive TV | B/C predictive TV | B/C top-1 agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4 | 7.6521 | 12.611 | 12.611 | 2105 | 2.9971e+05 | 2.9971e+05 | 4.9585 | 2.2789e-06 | 0.80744 | 3.8292e-06 | 1 |
| 128 | 4 | 7.2489 | 13.011 | 13.011 | 1406.5 | 4.474e+05 | 4.474e+05 | 5.7624 | -6.9543e-06 | 0.89077 | 2.3443e-06 | 1 |
| 256 | 4 | 7.0119 | 11.556 | 11.556 | 1109.8 | 1.0435e+05 | 1.0435e+05 | 4.5436 | 3.0573e-06 | 0.89945 | 2.2857e-06 | 1 |

No independent claims about quantum hardware, speed, entire language-model perplexity, or retrained architecture quality follow from this frozen-checkpoint diagnostic.
