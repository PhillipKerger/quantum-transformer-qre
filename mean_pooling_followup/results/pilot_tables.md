# Generated numerical pilot

Seed: 20261219. All data are synthetic.

Dense attention rows: 360; conditioned full blocks: 48.

## Balanced construction: paper versus standard scaling

| N | Paper attention error | Standard attention error (d=2) | Proved bound |
|---:|---:|---:|---:|
| 16 | 0.0624187 | 0.608859 | 0.0624797 |
| 64 | 0.0156237 | 0.608859 | 0.0156247 |
| 256 | 0.00390623 | 0.608859 | 0.00390625 |
| 1024 | 0.000976562 | 0.608859 | 0.000976562 |
| 2048 | 0.000488281 | 0.608859 | 0.000488281 |

## Full-block cancellation counterexample

| N | Attention TV | Attention output error | Mean residual centered norm | Final state trace distance |
|---:|---:|---:|---:|---:|
| 16 | 0.00195312 | 0.000488279 | 0.000244141 | 0.894426281 |
| 64 | 0.000488281 | 0.00012207 | 3.8147e-06 | 0.999512076 |
| 256 | 0.00012207 | 3.05176e-05 | 5.96046e-08 | 0.999998093 |
| 1024 | 3.05176e-05 | 7.62939e-06 | 9.31323e-10 | 0.999999993 |

## Validation ratios

Maximum observed TV / factorized bound: 0.0610333.
Maximum output error / factorized bound: 0.0237448.
Maximum output error / spectral bound: 0.932097.
Full-block certificates passed: 48/48.
Largest final-state error among conditioned random blocks: 0.000125887.

No task accuracy, perplexity, pretrained-model behavior, GPU speedup, or physical resource conclusion was measured.
