# Sampling a normalized attention row

[Measured costs and vector errors](results/summary.md) ·
[Sampler calibration](results/sampling.csv) · [Norm checks](results/deterministic.csv) ·
[Timing breakdown](results/timing.csv) · [Memory](results/storage.csv)

**Drawing a softmax index and estimating the average value vector have different
costs.** This experiment measures both on a single final query per head in
the first block of six trained classical decoders. The comparison includes
exact softmax, the mean and a first-order Taylor approximation. Only the
sampling algorithms draw random indices. All methods use the same projected
inputs in each row.

Across 3,360 heads and queries, the tight proposal counts agreed with
the predictions to within 0.068% when aggregated by law, length and
budget. At 131,072 tokens with direct spectral scales, each accepted
index required 1.000045 proposals on average. Even with 15,625 draws
the relative vector RMS error was **5.31%**. The cached mean and
first-order estimates had errors of 5.03 × 10⁻⁶ and 1.45 × 10⁻¹¹.
The Taylor query took 147 µs for eight heads, versus 2,113 µs for an
exact query, but its moment construction alone cost 26,591 µs.
The cached comparison is relevant when the summaries can be reused
or maintained incrementally. It excludes the shared scale calculation.

## What the experiment covers

* We use the three [FF checkpoints](../training_5090/README.md) and the
  three [SS checkpoints](../tight_5090/README.md) with 39,867,392 parameters
  and seeds 1701–1703. Each trained for 100,663,296 WikiText-103 targets at
  length 256. The two laws adapt the score denominator in
  [Guo et al., Theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24)
  to a causal prefix and one head at a time.
* We check the original [32 PG-19 test book hashes](../qwen_5090/scale/books.csv)
  and encode each book with the [training tokenizer](../training_5090/corpus.json)
  without extra special tokens. At lengths 256, 1,024, 4,096, 16,384, 32,768,
  65,536 and 131,072, the eligibility counts are 32, 32, 32, 32, 30, 20
  and 10 respectively. We take **all ten** books long enough for every length.
  For a book of T tokens, use the contiguous N tokens before exclusive
  index floor((T + 131072)/2). Every length ends on the same token within a
  book. [Window hashes](results/books.csv) use little-endian uint16 token IDs.
  These windows differ from the Qwen prediction targets.
* For each suffix we reset fixed Fourier positions to 0 through N − 1,
  extending the decoder's original expression. We apply token embedding,
  position addition, layer normalization and the actual first-block weight
  projections. The final query includes its own token. All eight heads
  contribute, giving 240 rows per law and length and 3,360 rows overall.
  **All texts are out of domain and all lengths above 256 are extrapolations.**
  There is no prefill of deeper layers, language quality evaluation or claim
  about end-to-end inference, coherent state preparation or quantum speedup.
* Projections use FP32 with TF32 disabled. Scores, softmax, value aggregation,
  norms and sampled estimates use FP64 on the stored projections. Tiny
  Taylor discrepancies near the FP64 roundoff floor are numerical diagnostics.
  They do not describe accuracy against a real-arithmetic model with ideal
  projections.

## Normalization and access model

Let X be the prefix of first-block layer-normalized inputs, q the last
projected query, and K,V the projected rows in a head. Define

    a = ||X||²
    b = max(||Wq||², ||Wk||², ||Wv||²)
    s = 1/(a b)
    z_i = s q · K_i
    p_i = exp(z_i) / sum_j exp(z_j)
    y = sum_i p_i V_i

Use Frobenius norms for FF and direct spectral norms for SS. The latter
use FP64 eigensolves on XᵀX and the 64 by 64 weight Gram matrices. Only the
final prefix is needed. SS training used numerical upper estimates.
[The audit](results/deterministic.csv) reports the ratio of the training
solver's denominator to the direct denominator on these inputs in FP64.
The 14 power steps on XXᵀ starting from ones are proportional to
X (XᵀX)¹³ Xᵀ 1, so the final estimate can be evaluated in feature space.
We never allocate an N by N matrix for long contexts.

In exact arithmetic submultiplicativity bounds the operator norm of the
full normalized QKᵀ by one, hence ||z||₂ ≤ 1. The sampler assumes uniform
random access to indices in the prefix, random access to projected K and
V rows and availability of the scale s. With replacement, propose i
uniformly and accept with probability exp(z_i − B).

* **Unit** uses the a priori envelope B = 1.
* **Tight** uses B = s ||q||₂ maxᵢ ||K_i||₂ with relative slack 10⁻¹².
  This Cauchy bound requires a stored maximum key norm per head, measured
  as its own full pass. Neither sampler uses the actual score maximum
  or partition function. We check both envelopes against the complete
  score row separately. These numerical checks do not constitute interval
  arithmetic certificates.

In the real-arithmetic model the accepted indices are IID from p. Writing
Z for the partition function, expected proposals per accepted index are
N exp(B)/Z ≤ exp(B + 1/√N) by Jensen. For M accepted values the average
is unbiased and its expected squared Euclidean error equals

    (sum_i p_i ||V_i||₂² − ||y||₂²) / M.

See the [derivation and assumptions](../classical_evaluation/docs/08_bounded_softmax_sampling.md).
The full row supplies these predictions for auditing only. The benchmark
also reports the best possible uniform-proposal envelope cost at the
counterfactual temperature q·K/√64, using the full maximum score, plus the
base-10 logarithm of the corresponding Cauchy cost. This uses the same
FF/SS-trained projections. It does not measure a conventionally trained
model. [Analytic controls](results/controls.csv) contrast constant negative
scores, balanced ±1/√N, a single unit spike and balanced ±1. The last only
satisfies an entrywise bound. Scalar values are ±1 in equal-size groups,
or 1 at the spike and 0 elsewhere for the sparse example.

## Reading the results

* There are 16 independent pseudorandom streams per row and envelope,
  batched four at a time. We reuse the first 64, 435, 4,096 and 15,625
  acceptances in each stream, so budgets are paired. The earlier
  [Qwen study](../qwen_5090/README.md) used three of these budgets for
  a different downstream prediction test. No pass threshold transfers.
  A short proposal block is extended without restarting. Sampling errors
  here use raw value vectors before the output projection or residual.
* `rmse` takes the square root after averaging squared vector norms.
  `relative_rmse` first divides each vector error by that row's ||y||₂.
  `value_rmse` instead uses the square root of the row's expected squared
  value norm. The 1% RMS budgets are rowwise ceilings computed from the
  analytic variance, conditional on the exact row. They are neither
  stopping rules used by the sampler nor guarantees for any single draw.
  Percentiles and frequencies are descriptive for this fixed cohort.
  Heads, books, seeds and paired budgets must not be treated as independent
  test documents.
* The deterministic mean uses a running sum of V. For first-order Taylor
  the sufficient statistics are sums of K, V and KᵀV. The output is
  (sum V + s q KᵀV)/(N + s q · sum K). The code checks it against direct
  dense weights proportional to 1 + z_i on every row.
* `logical_key_reads` counts all proposals up to each stopping position.
  Batched GPU kernels overshoot that position. `timed_padded_key_reads`
  measures the actual proposals generated in separate single-budget timing
  trials. There are M value reads per head. `timed_kv_fraction` divides
  padded key reads plus M by the exact 2N per-head KV row reads. These
  algorithmic counts exclude intermediate tensors and cache-line effects.
  They measure neither physical bytes transferred nor end-to-end cost.
* Each timing is synchronized wall time for eight heads on one final token.
  Each case has one warmup and five shuffled trials per stage. Reported
  medians and 95th percentiles aggregate the per-case medians. The sampler
  includes index generation, gathers, acceptance, compaction, host checks,
  and averaging. All kernels use eager PyTorch. Device launch overhead,
  floating-point precision, GPU clocks and allocator behavior matter.
  Timings compare these implementations on this machine.
* Cached-query times exclude hidden inputs, K/V projections, q projection,
  norm construction, scalar inversion and construction of method-specific
  metadata. We measure those separately. The unit sampler and exact query
  need K/V, q and s. Tight also needs the maximum key norm. Taylor needs
  its moments, q and s. The mean only needs a V sum and N. The measured
  joint KV projection is unnecessary for a standalone mean. Processing
  from raw tokens incurs context-dependent work even at fixed M.
* Storage counts cover the standalone FP64 arrays for each method. In
  addition to its moments Taylor needs the count N, as does the mean.
  At 131,072 tokens K/V alone occupy 1 GiB for eight heads, versus
  264 KiB for Taylor moments. Maintaining SS input statistics for future
  updates adds a 512 by 512 Gram matrix (2 MiB) and requires a norm
  solver. FF needs one scalar sum. Frozen weights, shared scales and
  the current query are excluded. `max_extra_bytes` measures the largest
  incremental PyTorch allocated-memory peak in each timed stage. It
  includes temporary vectorized buffers. It excludes pre-existing tensors,
  allocator reserves and non-PyTorch workspaces.

## Reproduction

From the repository root, regenerate all summary files from the compact
observations using NumPy and Matplotlib 3.7 or newer. This verifies protocol
and weight digests against the checked-in sources and run table, dimensions,
cohort, budget order, bound checks and moment identities.

```bash
python sampling_5090/report.py
```

[Metadata](results/meta.json) indexes [the compressed arrays](results/results.npz).
The leading dimension is case (law, seed, book ID, length). `rows` then
uses head and metric. `proposals` and `squared_error` then use envelope,
head, replicate and budget. `padded` uses envelope and replicate batch
for the longest accuracy stream. `seconds`, `peak_bytes` and `timed_padded`
use stage and trial. No training data, book text, token IDs or model
weights are included.

The GPU workflow uses PyTorch 2.8.0+cu128 and tokenizers 0.21.4. It requires
the matching [training artifacts](../training_5090/README.md) in
`tmp/training_text` and `tmp/trained`, the [SS checkpoints](../tight_5090/README.md)
in `tmp/tight_models`, and the [PG-19 cache](../qwen_5090/scale/data.md)
with `test/<book_id>.txt` beneath `PG19_DIR`. The default cache is
`../qwen-prefix-mean-5090/assets/pg19`. Checkpoint digests must agree
with both their local training records and the archived run table.
Independently retrained weights may differ. The offline report does not
need local checkpoints.

```bash
python sampling_5090/test_sampling.py
python sampling_5090/test_sampling.py --checkpoints
python sampling_5090/study.py --pilot
python sampling_5090/report.py --pilot
python sampling_5090/study.py
python sampling_5090/report.py
```

The pilot uses the longest eligible book and seed 1701 at all lengths for
both laws. Its outputs stay under `tmp/sampling_5090/pilot`. The full run
reuses those observations and resumes complete cells under a protocol,
device, data and checkpoint digest. It writes `sampling_5090/results`.
Independent timing runs should use a fresh work directory.
