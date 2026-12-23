# Four-model comparisons

Each model is compared with its own native next-token distribution. The thresholds are 0.05 for predictive total variation (TV) and 0.10 nat for the increase in negative log likelihood (ΔNLL).

## Phase 11C · Full-prefix interventions at 256 tokens

All rows use the same 62 articles. The bounds are marginal 95% article bootstrap endpoints. Qwen includes both top-k settings without selecting a winner.

| Model | Policy | Mean TV | TV upper | Mean ΔNLL | ΔNLL upper | Top-1 match |
|---|---|---:|---:|---:|---:|---:|
| Pythia-160M | top64 | 0.04493 | 0.05369 | 0.02227 | 0.07911 | 93.55% |
| Pythia-160M | t0.925 | 0.05257 | 0.06531 | -0.00209 | 0.04775 | 98.39% |
| OPT-125M | top128 | 0.03482 | 0.03940 | 0.03052 | 0.06350 | 96.77% |
| OPT-125M | t0.925 | 0.03964 | 0.04497 | -0.01884 | 0.01351 | 95.16% |
| SmolLM2-135M | top128 | 0.02072 | 0.02453 | -0.01614 | 0.00091 | 95.16% |
| SmolLM2-135M | t0.925 | 0.04035 | 0.04538 | -0.00572 | 0.02717 | 93.55% |
| Qwen3-4B-Base | top64 | 0.03103 | 0.03605 | 0.00185 | 0.02765 | 96.77% |
| Qwen3-4B-Base | top128 | 0.00990 | 0.01156 | -0.00174 | 0.00760 | 98.39% |
| Qwen3-4B-Base | t0.925 | 0.02947 | 0.03523 | -0.00828 | 0.01349 | 100.00% |

## Phase 11D · Final-position sampling

All entries below are simultaneous 95% upper endpoints. We paired the articles across models, lengths and budgets and recomputed each table separately. Each article contributes two targets and two trials per target.

### All three lengths · 60 articles and 72 means

| Model | N | 64 · TV | 64 · ΔNLL | 435 · TV | 435 · ΔNLL | 15,625 · TV | 15,625 · ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia-160M | 256 | 0.08241 | 0.06655 | 0.03600 | 0.04594 | 0.00577 | 0.00350 |
| Pythia-160M | 512 | 0.07848 | 0.10327 | 0.03430 | 0.03777 | 0.00568 | 0.00314 |
| Pythia-160M | 1024 | 0.08426 | 0.11473 | 0.03660 | 0.01565 | 0.00550 | 0.00623 |
| OPT-125M | 256 | 0.10293 | 0.12269 | 0.04068 | 0.06165 | 0.00708 | 0.00618 |
| OPT-125M | 512 | 0.10635 | 0.18452 | 0.04067 | 0.05460 | 0.00723 | 0.00464 |
| OPT-125M | 1024 | 0.12055 | 0.11965 | 0.04324 | 0.02495 | 0.00741 | 0.00854 |
| SmolLM2-135M | 256 | 0.09358 | 0.09946 | 0.03753 | 0.03972 | 0.00616 | 0.00341 |
| SmolLM2-135M | 512 | 0.09501 | 0.08552 | 0.04082 | 0.04553 | 0.00654 | 0.00327 |
| SmolLM2-135M | 1024 | 0.10466 | 0.15177 | 0.03994 | 0.01746 | 0.00648 | 0.00082 |
| Qwen3-4B-Base | 256 | 0.09217 | 0.09424 | 0.03628 | 0.03684 | 0.00583 | 0.00705 |
| Qwen3-4B-Base | 512 | 0.09545 | 0.12827 | 0.03438 | 0.02075 | 0.00578 | 0.00154 |
| Qwen3-4B-Base | 1024 | 0.08939 | 0.04028 | 0.03672 | 0.02298 | 0.00613 | 0.00343 |

### Shorter contexts · 64 articles and 48 means

| Model | N | 64 · TV | 64 · ΔNLL | 435 · TV | 435 · ΔNLL | 15,625 · TV | 15,625 · ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia-160M | 256 | 0.08070 | 0.05912 | 0.03518 | 0.04122 | 0.00567 | 0.00329 |
| Pythia-160M | 512 | 0.07719 | 0.09523 | 0.03367 | 0.03368 | 0.00559 | 0.00274 |
| OPT-125M | 256 | 0.10089 | 0.10901 | 0.04029 | 0.05600 | 0.00694 | 0.00533 |
| OPT-125M | 512 | 0.10433 | 0.17055 | 0.04011 | 0.05096 | 0.00713 | 0.00425 |
| SmolLM2-135M | 256 | 0.09322 | 0.09111 | 0.03715 | 0.03643 | 0.00605 | 0.00300 |
| SmolLM2-135M | 512 | 0.09497 | 0.08643 | 0.04054 | 0.04239 | 0.00647 | 0.00326 |
| Qwen3-4B-Base | 256 | 0.08994 | 0.08403 | 0.03545 | 0.03390 | 0.00575 | 0.00651 |
| Qwen3-4B-Base | 512 | 0.09396 | 0.11863 | 0.03466 | 0.01837 | 0.00575 | 0.00194 |

The [Phase 12 held-out table](validation.md) uses 64 other articles and marginal intervals at 435 draws.
