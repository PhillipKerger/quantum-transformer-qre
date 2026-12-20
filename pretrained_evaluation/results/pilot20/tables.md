# Pretrained frozen-checkpoint intervention: pilot results

Perplexity below is exp(mean NLL on one paired held-out target per sampled document), **not** full-corpus WikiText perplexity. Headwise Frobenius scaling unless specified in run metadata.

| N | Docs | A NLL | B NLL | C NLL | A sampled PPL | B sampled PPL | C sampled PPL | B−A NLL | C−B NLL | A/B predictive TV | B/C predictive TV | B/C top-1 agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 20 | 4.7061 | 12.624 | 12.624 | 110.62 | 3.0391e+05 | 3.0391e+05 | 7.9184 | -1.1557e-05 | 0.89222 | 5.7932e-06 | 1 |
| 128 | 20 | 4.2977 | 12.766 | 12.766 | 73.529 | 3.4996e+05 | 3.4996e+05 | 8.4679 | -8.5756e-08 | 0.87769 | 3.4327e-06 | 1 |
| 256 | 20 | 4.1635 | 13.102 | 13.102 | 64.299 | 4.9001e+05 | 4.9001e+05 | 8.9386 | 4.5865e-07 | 0.88295 | 2.6022e-06 | 1 |
| 512 | 20 | 4.1354 | 11.524 | 11.524 | 62.516 | 1.0109e+05 | 1.0109e+05 | 7.3883 | 2.3956e-06 | 0.87061 | 2.3445e-06 | 1 |
| 1024 | 20 | 8.0964 | 10.931 | 10.931 | 3282.6 | 55869 | 55869 | 2.8344 | -5.731e-06 | 0.9761 | 2.2006e-06 | 1 |

No independent claims about quantum hardware, speed, entire language-model perplexity, or retrained architecture quality follow from this frozen-checkpoint diagnostic.
