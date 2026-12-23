# Qwen3-4B-Base on one RTX 5090

For the full-prefix comparison on PG-19, see
[normalized attention, streaming Taylor and the temperature sweep](scale/README.md).

**435 independent draws per query head passed both predictive thresholds at all
three lengths.** It was the smallest passing budget among 64, 435 and 15,625.
The experiment changes one decoding position. It does not measure free-running
generation, establish an optimal budget or demonstrate quantum speedup.

## Results for the manuscript

The [held-out table](results/validation.md) adds one row to Phase 12 on exactly
the original 64 articles and targets. Qwen retained its native greedy prediction
in 127 of 128 trials. The intervals for ΔNLL and TV are marginal 95% article
bootstrap intervals. The thresholds apply to their upper endpoints.

| Model | Mean ΔNLL (nat) | Upper (≤0.10) | Mean TV | Upper (≤0.05) | Top-1 match |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Base | 0.00779 | 0.02422 | 0.02677 | 0.03088 | 99.22% |

The [four-model tables](results/comparisons.md) extend the [evidence notes](../docs/Quantum_Attention_Evidence.md)
with common articles and freshly computed intervals. Use each joint table in
full because the resampling population and simultaneous multiplier change.
Sane's three checkpoints use the archived per-article outcomes. Qwen was run
on the GPU. All comparisons use each model's own tokenizer and native baseline.

| Experiment | Shared articles | What changes | Data |
|---|---:|---|---|
| 11C | 62 | Top-64, top-128 or a 0.925 logit multiplier throughout the 256-token prefix | [Matched policies](results/policies_matched.csv) |
| 11D | 60 | Last-position draws, 256 / 512 / 1,024 tokens, 72 simultaneous means | [Upper endpoints](results/joint_upper.csv) · [Full intervals](results/joint.csv) |
| 11D, shorter contexts | 64 | Same draws, 256 / 512 tokens only, 48 simultaneous means | [Upper endpoints](results/joint_upper_short.csv) · [Full intervals](results/joint_short.csv) |
| 12 | 64 additional | Last-position draws at 435 and 256 tokens, two trials per article | [Validation](results/validation.csv) |

The [LaTeX held-out table](results/validation.tex) and [two LaTeX sweep tables](results/sweep.tex)
use `booktabs`. The [Qwen-only quality rows](results/quality.csv) follow the
original marginal format for 64, 64 and 60 articles respectively. The three
11C policies are reported separately, with no selection on these articles.

## Matching and uncertainty

* [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539)
  has 4,022,468,096 parameters, 36 layers, 32 query heads, eight KV heads and
  head width 128. The stored BF16 weights are expanded to FP32. Eager attention
  keeps Q/K normalization, rotary embeddings and native scaling. TF32 is disabled.
* We verify the [CNN/DailyMail 3.0.0 test shard](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/main/3.0.0),
  article hashes, character offsets, token boundaries and separately tokenized
  prefixes. We take the final N tokens before the cut without a chat template,
  padding or special tokens. The next Qwen token is the target. Absolute token
  losses differ across vocabularies, so we compare within-model changes.
* In 11D, the first targets of articles 4096, 2178, 433 and 4003 have 1,005,
  1,021, 1,023 and 1,010 preceding Qwen tokens. The three-length comparison
  drops both targets of those articles for every checkpoint. All 64 articles
  remain in the shorter comparison. Every pair is separated by at least 64
  tokens. In 11C, articles 4550 and 9536 have only 242 and 254 preceding
  tokens. The original 11C policies are recomputed on the eligible 62.
  The separate Phase 12 validation group has no exclusions.
* For 11D and 12, each trial starts from the same clean N−1 token cache. At
  each layer of the last position, each query head draws independently from
  its current attention distribution. The empirical frequencies replace the
  weights used to average values. A noisy layer thus changes subsequent
  layers. The native reference uses the same cache. We score log probabilities
  in FP64, measuring paired target NLL differences and half the L1 distance
  between full next-token distributions.
* Batch size is four. The NumPy multinomial seed sequence is
  `[study_seed, 3, N, batch_start, K, trial]`, with zero-based indices in
  retained order. Study seeds are 20261224 for 11D and 20261226 for 12.
  Average repeats and targets within articles before 10,000 article resamples.
  11D uses [the original maximum standardized deviation procedure](../Phase11D/src/robustness.py)
  with seed 20261224. Marginal intervals use the 2.5th and 97.5th percentiles
  with seeds 20261223 for 11C, 20261224 for 11D and 20261227 for 12.

## Access and precision

The [native row diagnostics](results/model_summary.csv) use the first 7N/8
keys for centering. Across the available 433,152 rows, no attention TV gap
exceeded 0.001 when rescoring the same FP32 vectors in FP64. This checks
fixed inputs only. On the separate held-out set, the 16-block envelope
reduced the count with G > N from 73,728 to 73,723 and with √G > N from
73,728 to 73,308. This diagnostic excludes summary construction and maintenance.

The [width-128 schedule](floors.md) extends the fixed loader and classical
vector counts. Fields requiring a calibrated routing policy or a second
precision archive are left empty. The loader floor counts independent
preparations even when multiple query heads share KV vectors.

## Measured runtime

The [complete run](results/timings.json) took **209 seconds** on one RTX 5090
under WSL2 with locally cached files and batch size four. Budget about four
minutes for a repeat on this machine, plus any first-time downloads and
installation. The times include CPU sampling and writing numerical archives.
Peak PyTorch GPU allocation was 17.56 GiB, with 18.13 GiB reserved.

| Stage | Seconds |
|---|---:|
| File checks and tokenization | 35.5 |
| Load weights to GPU | 34.7 |
| Phase 11C full-prefix policies | 11.6 |
| Phase 12 held-out validation | 7.9 |
| Phase 11D sweep at 256 | 25.6 |
| Phase 11D sweep at 512 | 36.2 |
| Phase 11D sweep at 1,024 | 57.7 |

The held-out and three sweep archives were byte-identical across two runs
with the same seeds. The first run omitted Phase 11C and took 198 seconds.
With sampling disabled, the cached intervention reproduced native log
probabilities exactly on every batch. The largest full-prefix versus cached
prediction TV on the first batch of each sampling study was 0.00000635.
These checks measure software consistency. The repeated run adds no new observations.

## Reproduce

From the repository root, rebuild all tables with Python 3.12 and NumPy 2
using only the checked-in numerical data.

```bash
python qwen_5090/tables.py
python -m unittest discover -s qwen_5090 -v
```

The three decoding tests also require the GPU software packages below but
can run on CPU. For a fresh capture, use an isolated Python 3.12 environment
on Linux or WSL2 with CUDA. The first command installs the CUDA 12.8 build.
The downloads need about 8.1 GB beyond the environment.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r qwen_5090/requirements.txt
python qwen_5090/inputs.py --download
python qwen_5090/run.py --results tmp/new_run
python qwen_5090/tables.py --results tmp/new_run
```

Use `--studies validation` to run just the held-out check, followed by
`python qwen_5090/validation.py --results tmp/new_run`. For the three-length
sweep use `--studies 256 512 1024` followed by
`python qwen_5090/sweep.py --results tmp/new_run`. A complete capture is
needed for `tables.py`. Files under `tmp/` are ignored.

The validation archive contains anchored document metadata, paired predictions,
native NLL and three log bounds, in the same order as the Phase 12 archives.
The length archives include the Phase 11D `test_quality` array and seven Phase
12 `rows` fields. No corpus text or model weights are distributed here.
