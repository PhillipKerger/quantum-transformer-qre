# Gemma 4 E4B replication on one RTX 5090

**Taylor matched 3,583 of 3,584 top predictions from the normalized
Gemma model.** Across all seven context lengths, that normalized model
remained far from native Gemma (mean prediction TV 0.795–0.816).
The 512 targets recur across lengths, so these counts are repeated
comparisons on 32 books.

This directory implements the [Qwen PG-19 protocol](../qwen_5090/scale/README.md)
for the language component of [Google's pretrained Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B).
Google reports 4.5B effective parameters and 8B including embeddings.
This comparison tests transfer to another architecture at a similar
effective scale. Its total parameter count is larger than Qwen3-4B's.

## What changed at 4,096 tokens?

Each model predicts its own 16 targets in each of the same 32 books.
The first target starts at exactly the same character in 31 books and
one character later in the other. Only two complete target spans match
across tokenizers. We use the Qwen protocol without a chat template or
extra beginning-of-sequence token. Per-token losses are comparable
**within** each model.

| Frozen model | Normalization penalty, nats/token | TV to native | TV to mean | TV to Taylor | Taylor top-1 matches |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Base | 9.85 | 0.9900 | 0.00867 | 0.00071 | 512/512 |
| Gemma 4 E4B | 4.25 | 0.8080 | 0.00106 | 0.000081 | 512/512 |

Each TV is half the L1 distance between full next-token distributions,
averaged over targets. The common reference within a row is that
model's **exact projected-normalized softmax**. The loss penalty is its
NLL minus native NLL. Matching the normalized model closely can still
mean losing much of the original model's predictive ability.

### Can a different multiplier preserve both?

The sweep did not find a setting that passed both the Qwen study's
native-fidelity criteria (excess NLL ≤ 0.10 and native TV ≤ 0.05)
and the linear approximation criterion (TV ≤ 0.01) using simultaneous
upper confidence endpoints. At 4,096 tokens, 0.975 × native reduced
loss by 0.086 nats per token, yet changed the predictive distribution
by 0.073 TV. Its guarded linear replacement was 0.809 TV away.
Improved held-out loss alone does not imply preservation of predictions.
The grid and guard test specific interventions, without excluding
alternative approximations or intermediate settings.

At 4,096 tokens the median conditional log₁₀ loader Toffoli estimate
for a single Gemma row went from 6.12 under normalization to 14.00
at native scale for local layers, and from 7.26 to 15.44 for global
layers. This is one centered-key construction at ε = 0.001. The figures
are neither lower bounds nor a full cost for Guo et al.'s architecture.

See the paired [CSV](results/paired_lengths.csv) and
[LaTeX](results/lengths.tex) tables for all lengths. The
[sweep table](results/sweep.tex) gives separate local and global costs.
The [quality file](results/quality.csv) includes signed loss changes,
prediction TV, greedy agreement and book-level uncertainty. The
10,000 resamples use the same ordered books at every length, with
pointwise percentile intervals and simultaneous intervals over the
Gemma study's four threshold metrics.

## What changes when the local window fills?

![End-to-end predictive distances and final-row distance to uniform](results/lengths.png)

In panel A, bands are pointwise 95% book intervals. Panel B averages
final-query attention-row TV to uniform over books, heads and layers
within each group. From 512 to 16,384 input tokens, the sliding layers
stayed near 0.000044 while global layers fell from 0.0000376 to
0.00000096. The relevant length for a row is its number of visible
keys. Other layers can still transmit information from earlier tokens.

At 16,384 tokens, native and normalized NLL were 1.923 and 6.533
nats per Gemma token. The paired increase was 4.610 (pointwise 95%
interval 4.405 to 4.827). The normalized model was 0.000470 TV from
mean and 0.0000411 TV from Taylor. This gap is larger than the
discrepancies in the [short reference checks](results/validation.json).
Those checks do not bound all long-context numerical errors.

## Timing and memory

The [pilot](results/pilot.json) projected 25 min 3 s for the test sweep.
The [measured run](results/run.json) spent 25 min 9 s in test batches
and 30 min 19 s through the last archive, including model verification,
loading, validation, pilot and cache benchmarking. Peak PyTorch allocation
was 22.45 GiB. Downloads, Python imports and CPU reporting are separate.

At 16,384 tokens the measured cache used 966.7 MiB for exact normalized
softmax, 102.4 MiB for Taylor and 35.1 MiB for mean. The largest cached
versus uncached TV across all lengths and variants was 0.00000602.
See [timings](results/timings.csv) and [trials](results/benchmark.csv).
The CPU was also running the independent spectral audit during the
benchmark, so host overhead and the short decode trials limit speed
comparisons. The cache figures are specific to this implementation.

## Reproduce

Use Python 3.12 on Linux or WSL2 in a separate environment from Qwen.
Gemma 4 needs a newer Transformers release. Run from the repository root.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r gemma_5090/requirements.txt
python -m unittest gemma_5090.test_attention gemma_5090.test_report gemma_5090.test_model -v
python gemma_5090/smoke.py
```

The pinned pretrained model is publicly downloadable. The GPU smoke test
uses random weights and discards its outputs. Keep books, token IDs and
checkpoint files outside the published results.
See the [data and pairing protocol](data.md) for local paths and hashes.

```bash
python gemma_5090/inputs.py --download
python gemma_5090/study.py --time-first
python gemma_5090/report.py --plot
python gemma_5090/tables.py
python -m unittest gemma_5090.test_results
```

Use `--pilot` alone to stop after timing. The pilot checks native attention on validation books at lengths 256 and
2,048, compares normalized attention, mean and Taylor against dense FP64
rows at 256, and times the full set of interventions for one validation
batch of each size. Repetition in the timing batches matches GPU shapes.
The time estimate covers the test sweep only. The full command separately
times prefill and eight single-token cache steps in random order across
three trials, and checks against uncached predictions. Cache bytes count
unique backing storage in the attention implementation.

Use `--model PATH` for an existing snapshot when preparing
inputs and running the study. Use fresh `--results PATH` and `--work PATH`
for changed code. A stopped sweep resumes at batch boundaries with the
same revision and anchor hashes. The report can be rebuilt on CPU with
NumPy and Matplotlib.

## Fitting the pretrained model

The official checkpoint is a single BF16 file. We load the text
parameters in FP32. The full 262,144-way output projection remains
tied to the complete input embedding. Gemma 4 also looks up a separate
10,752-wide per-token embedding that supplies all 42 layers. The loader
retains the rows for all IDs in these evaluation windows, with an exact
integer remapping. Unknown IDs raise an error. This is a lookup
optimization for fixed inputs and teacher forcing. It does not reduce
the output vocabulary or quantize weights. The loader test compares
the compact lookup and resulting logits against unmodified Gemma 4.

The decoder has 35 sliding layers (512 keys, width 256) and seven
global layers (width 512). All have eight query and two KV heads.
The last 18 reuse keys and values from earlier layers. The hook runs
after this sharing and preserves the native unit score multiplier,
the per-layer inputs and final logit softcap. Cache measurements include
the actual per-layer histories maintained by this implementation after
eight updates. Sharing projections does not imply that all evictions
and summaries share backing storage.

## Interpretation

* All 16 teacher-forced targets stay fixed within a book as the context
  grows from 256 to 16,384 tokens. The primary comparison uses the same
  eligible books at every length. Report token boundary shifts from
  `anchors.csv` and compare differences relative to each native model.
* Gemma's own embeddings, RoPE, grouped heads, Q/K normalization,
  projection weights and layer schedule are preserved. The native score
  scale comes from each attention module. FP32 execution disables TF32.
  Every intervention applies at every layer and every position.
* The normalized score divides each post-RoPE dot product by the product
  of the two Frobenius norms over **visible** projected queries and keys.
  It tests the projected-vector intervention from Qwen. The separate
  [matched training study](../tight_5090/README.md) directly varies
  input and weight norms. Both are classical experiments.
* In local layers the window includes the current token. Cumulative sums
  and the Taylor matrix remove expired terms. Local cache storage includes
  values for eviction and, for Taylor, keys as well. Only the global
  running summaries are independent of context length without eviction.
  A bound proportional to the inverse visible length stops shrinking
  after the local window fills.
* The same [12 settings](../qwen_5090/scale/design.py) are swept at
  256, 1,024 and 4,096 tokens. Outside the normalized condition the linear
  control uses a positivity guard. The remaining lengths compare native
  softmax, normalized softmax, running mean and normalized Taylor.
  See the [shared definitions](../qwen_5090/scale/methods.md).
* `quality.csv` gives end-to-end changes and book-level uncertainty.
  `diagnostics.csv` and `resources.csv` separate local from global layers.
  Each resource row uses its visible key count and actual head width with
  the [same conditional resource model](../qwen_5090/scale/resources.md).
  Counts concern one square-root softmax state, with different oracle
  assumptions for different routes. They do not price a transformer.
