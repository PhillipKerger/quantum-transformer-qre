# Rejection sampling on trained heads

3,360 final attention rows with 16 random streams per envelope and row.
Every length above 256 extrapolates past the training context.
Each vector error below is the RMS of the Euclidean error divided by
the norm of that row's exact softmax output. These are descriptive
summaries over the fixed cohort. No language-model predictions were tested.

## Logical proposals per acceptance and relative vector RMS error

Proposal columns report measured stopping counts at 15,625 accepted indices.
Vector sampling columns use the tighter Cauchy envelope. The two envelopes
target the same distribution. [All budgets and analytic checks](sampling.csv).

| Law | Tokens | Unit | Tight | Mean | Taylor | 435 draws | 15,625 draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF | 256 | 2.7181 | 1.000091 | 6.39e-05 | 2.48e-09 | 0.279 | 0.0467 |
| FF | 1,024 | 2.7187 | 1.000027 | 1.35e-05 | 1.39e-10 | 0.289 | 0.0485 |
| FF | 4,096 | 2.7183 | 1.000007 | 3.33e-06 | 9.16e-12 | 0.31 | 0.0517 |
| FF | 16,384 | 2.7180 | 1.000002 | 8.12e-07 | 6.25e-13 | 0.315 | 0.0526 |
| FF | 32,768 | 2.7185 | 1.000001 | 4.29e-07 | 1.53e-13 | 0.314 | 0.0525 |
| FF | 65,536 | 2.7184 | 1.000000 | 1.96e-07 | 4.27e-14 | 0.319 | 0.0531 |
| FF | 131,072 | 2.7181 | 1.000000 | 1.05e-07 | 1.05e-14 | 0.318 | 0.0529 |
| SS | 256 | 2.7181 | 1.020162 | 0.00234 | 2.77e-06 | 0.28 | 0.0467 |
| SS | 1,024 | 2.7181 | 1.004444 | 0.000531 | 2.11e-07 | 0.291 | 0.0486 |
| SS | 4,096 | 2.7186 | 1.001246 | 0.00014 | 1.33e-08 | 0.309 | 0.0517 |
| SS | 16,384 | 2.7181 | 1.000352 | 3.94e-05 | 9.41e-10 | 0.317 | 0.053 |
| SS | 32,768 | 2.7181 | 1.000181 | 2.07e-05 | 2.4e-10 | 0.317 | 0.0532 |
| SS | 65,536 | 2.7184 | 1.000090 | 1.06e-05 | 6.08e-11 | 0.319 | 0.0536 |
| SS | 131,072 | 2.7182 | 1.000045 | 5.03e-06 | 1.45e-11 | 0.319 | 0.0531 |

## Calibration

* Unit envelope. Largest relative deviation from predicted proposal cost 0.314%. Observed / predicted vector MSE 0.9884 to 1.0101 across laws, lengths and budgets.
* Tight envelope. Largest relative deviation from predicted proposal cost 0.068%. Observed / predicted vector MSE 0.9883 to 1.0109 across laws, lengths and budgets.

## Predicted budgets for 1% vector RMS error

Medians over individual rows, based on full-row moments. The reference
magnitude is either the RMS norm of one sampled value or the norm of the
exact output. These are theoretical sample counts for this estimator.
No high-probability guarantee follows from an RMS target.

| Law | Tokens | 1% of value RMS | 1% of output norm |
|---|---:|---:|---:|
| FF | 256 | 9,725.0 | 353,248.0 |
| FF | 1,024 | 9,748.0 | 385,664.0 |
| FF | 4,096 | 9,778.5 | 440,155.5 |
| FF | 16,384 | 9,773.0 | 429,998.0 |
| FF | 32,768 | 9,773.0 | 430,068.0 |
| FF | 65,536 | 9,779.0 | 440,737.0 |
| FF | 131,072 | 9,779.5 | 442,541.5 |
| SS | 256 | 9,722.5 | 349,358.0 |
| SS | 1,024 | 9,752.0 | 392,056.0 |
| SS | 4,096 | 9,777.0 | 437,288.5 |
| SS | 16,384 | 9,773.5 | 430,668.5 |
| SS | 32,768 | 9,777.0 | 438,267.5 |
| SS | 65,536 | 9,781.0 | 445,680.5 |
| SS | 131,072 | 9,783.0 | 449,465.5 |

## Measured query and setup times

Microseconds per batch of eight heads on one final token. Median of five
synchronized wall-clock timings per case, then median across cases.
Cached queries omit setup. Setup columns give selected separate stages.
Tight queries include the bound calculation from a stored maximum key norm.
See [all stages](timing.csv) and [stored bytes](storage.csv) for the full
costs, including scale construction and Taylor moments.

| Law | Tokens | Exact | Mean | Taylor | Tight 435 | Tight 15,625 | KV setup | Input norm | Max K | Taylor setup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FF | 256 | 83.4 | 29.1 | 105.5 | 553.9 | 564.5 | 81.4 | 67.9 | 38.9 | 131.7 |
| FF | 1,024 | 110.1 | 36.5 | 119.3 | 589.9 | 595.7 | 100.6 | 69.9 | 49.6 | 292.5 |
| FF | 4,096 | 127.4 | 41.3 | 223.3 | 1426.9 | 1309.9 | 164.2 | 92.2 | 80.4 | 945.5 |
| FF | 16,384 | 318.2 | 38.4 | 113.1 | 553.5 | 690.0 | 598.9 | 148.8 | 142.6 | 3409.3 |
| FF | 32,768 | 571.2 | 42.1 | 134.0 | 590.4 | 704.4 | 1120.6 | 396.7 | 243.4 | 6763.0 |
| FF | 65,536 | 1087.9 | 42.1 | 118.5 | 579.6 | 706.2 | 2101.3 | 800.1 | 425.9 | 13406.2 |
| FF | 131,072 | 2120.1 | 44.2 | 127.1 | 635.9 | 732.3 | 4057.8 | 1635.0 | 757.6 | 26707.8 |
| SS | 256 | 110.9 | 39.5 | 136.9 | 1050.4 | 595.7 | 114.7 | 8379.0 | 54.6 | 131.9 |
| SS | 1,024 | 118.7 | 41.6 | 146.1 | 1019.3 | 933.8 | 118.3 | 9421.9 | 61.1 | 335.1 |
| SS | 4,096 | 141.0 | 39.7 | 140.0 | 650.2 | 1011.8 | 165.0 | 10668.4 | 79.3 | 913.0 |
| SS | 16,384 | 330.6 | 49.9 | 271.5 | 1521.6 | 1413.1 | 610.6 | 15566.5 | 154.2 | 3422.5 |
| SS | 32,768 | 567.7 | 37.5 | 126.8 | 578.3 | 700.7 | 1110.0 | 22085.2 | 240.6 | 6737.7 |
| SS | 65,536 | 1084.1 | 42.9 | 139.0 | 1189.2 | 1044.3 | 2101.4 | 35060.2 | 427.0 | 13362.3 |
| SS | 131,072 | 2112.9 | 46.0 | 147.2 | 758.9 | 772.6 | 4057.6 | 61171.7 | 752.2 | 26590.9 |

![Cost and error tradeoffs](tradeoff.png)
