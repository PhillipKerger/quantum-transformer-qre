# Phase 12 | Attention query limits and the price of access

The primary result is in Theory.md. Figures.pdf shows the access thresholds and head-level diagnostics. The meeting brief is Phase12_Report.html. This directory is additive to the original research repository. The original study protocol and results remain the reference for Phase 11D.

The [validation addendum](validation/README.md) tests the fixed budget on 64 additional articles at 256 tokens and compares two envelopes. The original exploratory report below predates that check. No new draw budget was selected.

## How to inspect or reproduce

1. For offline analysis run `python analyze.py` followed by `python report.py` from this directory. Use NumPy 2 and Matplotlib 3.11. All necessary numerical arrays are included. The report uses the Python standard library. For a fresh analysis retain all twelve captured result archives and the ten input files. Hashes in SHA256SUMS describe the delivered copy.
2. For complete recapture place Phase12 alongside Phase11D and Phase11C in the original repository. Run from the repository root with the existing verified 11B checkpoints, corpora and tokenizers. Use Python 3.12, torch 2.7.1, transformers 4.51.3, NumPy 2.2.6 and pyarrow 19.0.1. Set QC_NO_RPC=1. Run `python Phase12/extract.py`, `python Phase12/capture.py`, then `python Phase12/precision.py`. The capture script skips existing model archives, so move the nine model archives to a backup before recapture. Rebuild the analysis afterwards. The archive contains no checkpoint weights or article text.
3. extract.py takes the base cost and precision arrays from Phase11D/inputs and the cost floors from Phase11D/results/floors.csv. Original cc encoding is one million times log10 CCX. The replay checks metadata equality against anchors11d.json. Ordering is article then target, then zero-based layer and head. Each model-length archive has dimensions 128 × layers × heads × 7. Pythia and OPT have 12 × 12 heads, SmolLM2 has 30 × 9. All heads contribute equally within a model. Correlated heads and positions are descriptive observations.

## Reading the results

The first six coordinates in each record give the score range, maximum, log partition sum, Cauchy upper bound U, N times the largest probability and ln G. Last is TV between native attention and FP64 scoring of fixed cached FP32 inputs. Scores use the original scaling. Keys are centered on the first 7N/8 rows. A shared shift preserves probabilities. The cache needs a mean and a radius computed by a linear build. With that center frozen, keep the larger of the previous radius and the new key distance in O(d) work per append. A new center entails a new scan. Each tested length has its own center. Bounds use real arithmetic on stored vectors. Allow outward rounding for certified implementations.

For a uniform proposal, G = N exp(U)/Z is the expected trial count for one accepted sample. Setting U to the observed maximum gives Np_max but the scan to find it is chargeable. The log excess over the best envelope equals U minus the maximum. An alternative online implementation stores centers and radii for fixed-size blocks, scores those summaries, then uses the maximum of the block bounds. This costs a query per block plus maintenance. No speed claim for that alternative is included.

The paired Pythia experiment runs the whole cached prefix and final position with FP32 or FP64 arithmetic on the same checkpoint values. The FP64 version recomputes rotary frequencies with base 10000 and forces the eager attention softmax to stay in double precision. It does not recover precision lost when the pretrained weights were stored. TV compares normalized attention rows and final vocabulary distributions. A flip is a change of the greedy next-token ID. ΔNLL is double minus single in nats. The independent-draw intervention is disabled in both paths.

## Cost and structural controls

access.csv compares an illustrative M versus √M proxy with a separate conservative exclusion threshold. The latter uses only the query proof with no setup adjustments. A nonpositive break-even price leaves no strict saving at nonnegative prices. fixed_schedule.csv assumes the listed build, update and output costs are unavoidable quantum extras expressed as multiples of classical work A. These are scenarios. growing.csv totals one query at each of the three lengths, excluding overhead. No intermediate lengths are interpolated.

structured.csv uses seed 1222, random unit values in eight dimensions, balanced classes and deterministic tie breaking for top-64. Score = ln N for the queried class and 0 elsewhere. Each full-landmark Nyström computation uses one representative per class. The omitted-class case removes its representative. The rejection column assumes a known tight upper bound. RMS435 is the exact expected root mean squared vector error under independent sampling. Top-64 uses a full score scan. No vocabulary loss is implied.

## Remaining scope

The fixed 435-draw setting comes from earlier work. This phase does not tune K on the exposed evaluation articles. A separately calibrated, fresh-document test would be necessary to claim a new passing budget. No universal circuit lower bound, end-to-end decoder timing, or priority claim follows. For the joint paper, reconcile the separate synthetic prefill timing study against its latest logs and add any new checkpoints only after checking the same output and precision definitions.
