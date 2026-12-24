# Gemma 4 E4B replication on one RTX 5090

This directory implements the [Qwen PG-19 protocol](../qwen_5090/scale/README.md)
for the language component of [Google's pretrained Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B).
Google reports 4.5B effective parameters and 8B including embeddings.
This comparison tests transfer to another architecture at a similar
effective scale. Its total parameter count is larger than Qwen3-4B's.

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
