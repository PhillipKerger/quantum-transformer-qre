# Phase 12 held-out check at 256 tokens

Each model used the same 64 articles and target offsets. We averaged two final-position simulations per article with 435 draws per query head per layer. Intervals are marginal 95% percentile limits from 10,000 article resamples. Both upper limits must meet their respective thresholds.

| Model | ΔNLL in nats (limit 0.10) | Predictive TV (limit 0.05) | Greedy agreement |
|---|---|---|---|
| Pythia-160M | 0.00002 [-0.01328, 0.01334] | 0.02620 [0.02304, 0.02953] | 96.88% |
| OPT-125M | 0.00955 [-0.00435, 0.02346] | 0.03394 [0.02905, 0.03970] | 91.41% |
| SmolLM2-135M | 0.00220 [-0.01415, 0.01896] | 0.03000 [0.02635, 0.03380] | 95.31% |
| Qwen3-4B-Base | 0.00779 [-0.00704, 0.02422] | 0.02677 [0.02302, 0.03088] | 99.22% |

## Access sensitivity

Counts compare the centered norm bound with the capped block bound on native rows.

| Model | Rows | G > N (norm → capped) | √G > N (norm → capped) |
|---|---:|---:|---:|
| Pythia-160M | 9,216 | 9,216 → 9,216 | 9,036 → 8,500 |
| OPT-125M | 9,216 | 8,931 → 8,898 | 8,144 → 6,476 |
| SmolLM2-135M | 17,280 | 17,276 → 17,176 | 17,024 → 15,713 |
| Qwen3-4B-Base | 73,728 | 73,728 → 73,723 | 73,728 → 73,308 |
