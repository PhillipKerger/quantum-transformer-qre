# Normalized attention and the cost of recovering Qwen predictions

**Streaming first-order Taylor closely reproduces the normalized model.
Normalization substantially changes the model being reproduced.**
On 32 matched PG-19 books, the normalized model lost 9.61–9.91 nats per
token relative to native Qwen3-4B-Base. Taylor tracked its predictions
to within 0.00251 mean total variation (TV) at each of seven lengths.

This is a causal, projected-vector analogue of the score constraint in
[Guo et al.](https://arxiv.org/pdf/2402.16714v3#page=24). Each query
uses the product of its head's visible-prefix Q and K Frobenius norms.
The model retains Qwen's RMS normalization, rotary embeddings and grouped
KV heads. These experiments change a frozen checkpoint at every layer
and token. They do not test training with the constraint, reproduce
Guo's full circuit or establish classical simulability of arbitrary
quantum transformers.

[Quality and intervals](results/quality.csv) · [Cost estimates](results/resources.csv) ·
[Timing and memory](results/timings.csv) · [LaTeX length table](results/lengths.tex) ·
[LaTeX sweep table](results/sweep.tex)

## 1. Full-prefix mean and Taylor comparisons

Each length uses the same 512 predictions, with 16 consecutive observed
targets per book. TV compares the entire predicted vocabulary distribution
with **exact normalized softmax**. NLL is negative log-likelihood in
nats per target. Taylor top-1 is agreement with normalized softmax.

| Tokens | Native NLL | Normalized NLL | Native TV | Mean TV | Taylor TV | Taylor top-1 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2.448 | 12.163 | 0.9894 | 0.02733 | 0.00250 | 99.02% |
| 512 | 2.399 | 12.226 | 0.9905 | 0.01965 | 0.00188 | 100% |
| 1,024 | 2.288 | 11.896 | 0.9891 | 0.01548 | 0.00135 | 99.80% |
| 2,048 | 2.229 | 12.087 | 0.9906 | 0.01476 | 0.00144 | 100% |
| 4,096 | 2.190 | 12.042 | 0.9900 | 0.00867 | 0.00071 | 100% |
| 8,192 | 2.189 | 12.037 | 0.9905 | 0.00466 | 0.00029 | 100% |
| 16,384 | 2.163 | 12.074 | 0.9912 | 0.00273 | 0.00026 | 100% |

![TV from normalized softmax and batch-one cache size by context length](results/lengths.png)

Shading shows marginal 95% book bootstrap intervals. Using the stricter
simultaneous upper endpoints, Taylor met the 0.01 TV criterion at every
length. Mean met it at 8,192 and 16,384 tokens. These are average-case
results. The largest single book mean TV for Taylor at 256 was 0.0261.
At 16,384 both approximations matched all 512 normalized greedy choices,
while native Qwen matched just three. The mean relative final hidden-state
errors at that length were 0.00776 for mean and 0.00081 for Taylor.

## 2. Temperature, accuracy and state preparation

The 12 settings include the normalized endpoint, three geometric
interpolations and eight fixed fractions of the native logit scale,
including 1. All three sweep lengths use all 32 books. The fidelity
criteria are simultaneous 95% upper endpoints of at most 0.10 extra
nat/token and 0.05 TV from native Qwen.

**0.925 was the smallest tested fixed multiplier to pass at all three
lengths.** Using 0.875 missed the TV criterion. At 256 tokens its point
estimate passed but its joint upper endpoint missed. Intermediate
multipliers are untested. No sweep cell passed both native criteria and
came within 0.01 mean TV of either classical approximation.

| Tokens | Scale | Extra NLL | TV to native | TV to linear | Degree | Median amplification length | Median loader CCX |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 256 | Norm | 9.7150 | 0.9894 | 0.00250 | 1 | 17 | 4.51 × 10⁵ |
| 256 | 0.925 | −0.0006 | 0.0253 | 0.98936 | 29 | 2.77 × 10⁷ | 1.08 × 10¹³ |
| 1,024 | Norm | 9.6086 | 0.9891 | 0.00135 | 1 | 17 | 1.32 × 10⁶ |
| 1,024 | 0.925 | 0.0047 | 0.0290 | 0.98917 | 30 | 6.64 × 10⁷ | 8.06 × 10¹³ |
| 4,096 | Norm | 9.8522 | 0.9900 | 0.00071 | 1 | 17 | 4.67 × 10⁶ |
| 4,096 | 0.925 | 0.0052 | 0.0331 | 0.98911 | 32 | 1.42 × 10⁸ | 6.42 × 10¹⁴ |

![Predictive quality, linear approximation and loader estimates as logit scale changes](results/sweep.png)

Panels A and B compare each exact softmax model against native Qwen.
Panel C compares the exact model with a streaming linear model at the
same setting. Dashed lines mark the TV thresholds. At Norm the linear
model uses plain first-order Taylor. Elsewhere a positivity guard can
flatten its scores. At 0.925 and 4,096 tokens, 96.1% of the final rows
on the exact trajectory would have at least one negative unguarded
weight. The failure of this extension says little about other classical
approximations.

Panel D and the last three columns use the repository's **centered
diagonal construction**, with classical query and cached key access.
They summarize 36,864 final rows per setting, with error budget 0.001
for one square-root softmax state. At 4,096 tokens the increase from
Norm to 0.925 is driven chiefly by amplification. Moving from 1 to
0.925 still saves about 60% of the median loader count.

The estimate is highly sensitive to the access assumption. At 4,096
and 0.925, the median centered signal count is 4.68 billion. Granting
free row extrema, direct diagonal access and the partition sum gives
8,957 signals for a different construction. The [cost table](results/resources.csv)
also includes a Guo-style matrix block-encoding control. These are
conditional construction budgets. They exclude the rest of the model
and establish no lower bound or quantum runtime. See the
[resource methods](resources.md) for definitions.

## Performance on one RTX 5090

The two studies shared model passes at 256, 1,024 and 4,096 tokens.
The full FP32 capture took **26 min 33 s** including loading and checks.
The separate benchmark took **2 min 56 s**, including its own load.
Allow about 30 minutes on this machine with inputs cached, plus setup,
pilot and reporting time. Peak PyTorch allocation was 17.94 GiB during
capture and 21.95 GiB when benchmarking the full cache.

| Normalized model | Cache at 16,384 | Prefill (16,376 tokens) | Cached step | Step range |
|:---|---:|---:|---:|---:|
| Exact softmax | 4,608.01 MiB | 4.758 s | 137.0 ms | 135.8–138.5 ms |
| Running mean | 0.14 MiB | 2.566 s | 20.0 ms | 18.2–43.8 ms |
| Streaming Taylor | 18.29 MiB | 2.983 s | 44.4 ms | 42.7–114.8 ms |

Medians of [three batch-one trials](results/benchmark.csv), each with
eight cached steps. The cache is the live attention state across all
36 layers. Taylor used about 1/252 of the exact state at this length.
The exact implementation concatenates and expands keys and values on
each step. Timings varied substantially, particularly for Taylor, and
should not be generalized to optimized inference engines.

[Independent checks](results/validation.json) used two validation books
at 256 tokens. All four paths retained the reference top token on all
32 predictions. Maximum prediction TV was 0.0000043 vs stock eager Qwen
for native and below 0.000059 vs dense reference attention for the
other paths. Across all lengths the largest cached vs uncached TV was
below 0.000224. That comparison tests numerical consistency and is separate
from the uncached full-prefix accuracy measurements.

## Reproduction

The [methods](methods.md) include the row error proof, metrics, interval
procedure, archive layout and timing protocol. The [data notes](data.md)
describe the matched test windows and two separate validation books.

Recompute the numerical tables from the committed NPZ and CSV data
with Python 3.12 and NumPy 2. Matplotlib 3.11.2 was used for the figures.
Run from the repository root.

```bash
python qwen_5090/scale/summarize.py
python qwen_5090/scale/plot.py
```

For a fresh GPU run, use an isolated Python 3.12 environment under Linux
or WSL2. The first two downloads can be skipped if the verified model
and PG-19 windows already exist in `tmp/`.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r qwen_5090/requirements.txt matplotlib==3.11.2
python qwen_5090/inputs.py --download-model
python qwen_5090/scale/books.py --download
python -m unittest discover -s qwen_5090/scale -v
python qwen_5090/scale/capture.py --work tmp/replay_batches --results tmp/replay
python qwen_5090/scale/benchmark.py --results tmp/replay
python qwen_5090/scale/summarize.py --results tmp/replay
python qwen_5090/scale/plot.py --results tmp/replay
```

Reuse the same `--work` folder to resume an interrupted capture with
identical code and inputs. Choose a new folder for an independent rerun.
The [capture log](results/run.json) gives hardware, versions, batch sizes,
times and memory. `--lengths 256` is available for a short capture.
The full report requires all seven lengths and the benchmark.
