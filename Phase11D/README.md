# Phase 11D · Tail cost, matched outputs and sampling

Read Phase11D.html for the main results and docs/PROOF.md for the conditional resource bounds. This is an additive companion to the original quantum-transformer-qre repository. Contains no model weights, text, token sequences, credentials, or private paths. Do not pool these observations with earlier cohorts. All three checkpoints share the same 64 new news articles.

## Reproduce without models

Use Python 3.12 and NumPy 2.x. Make a copy of this folder to keep the delivery manifest unchanged. Run from the copy.

~~~bash
python src/floors.py
python src/reanalyze.py
python src/direct.py
python src/study.py
python src/robustness.py
python src/audit.py
python src/report.py
# Optional check with Node.js
node src/check_panel.js
~~~

Analysis reads inputs/*.npz and the metadata exported by the original model process. The 11C CSV subset is checked against the earlier manifest. The 10D plan export can be regenerated from the original project root with python Phase11D/src/export_plan.py. Narrative interpretation in the HTML and handoff applies to this run.

## Replay the model experiment

Place this directory alongside Phase11C in a separate working copy of the original project. Check upstream_sha256.json against the local dependencies. Use the original verified 11B model and corpus files. The original CPU process used torch 2.7.1, transformers 4.51.3, NumPy, pyarrow, four torch threads and local eager attention. From the repository root, run

~~~bash
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pretrained_evaluation/.venv/bin/python -u Phase11D/src/experiment.py > Phase11D/replay.txt
cd Phase11D
python src/study.py replay.txt
python src/robustness.py
python src/audit.py
python src/report.py
# Optional check with Node.js
node src/check_panel.js
~~~

The source machine was read-only after reconnection. QC_NO_RPC=1 used the existing 11C non-RPC import stub to avoid a Torch temporary file. It raises if distributed RPC is invoked. The actual model run passed the script in memory and streamed compressed packets to a writable workspace. The importer checks their lengths and SHA-256. A normal writable installation can leave QC_NO_RPC unset. Low-level CPU and cache roundoff can vary by platform. A calibration and test split was specified in code, without formal preregistration. A preliminary two-example smoke test checked the cache patch on test positions. Do not describe later analyses as blinded.

## Data dictionary

- inputs/anchors11d.json contains 32 policy-calibration records then 128 ordered test positions. Each adjacent pair of test rows belongs to one article. The character cut is shared across models. Token counts and vocabulary targets can differ.
- Each model and length file contains cal_ and test_ arrays. cc is log10 loader CCX in millionths, stored as int64. bits and degree are integers. Axes are position, flattened layer-major query head, method (base, diagonal, balanced). variance is normalized trace variance. gap is TV between the renormalized native FP32 attention probabilities and the FP64 product of captured FP32 inputs. Both are float32 and indexed by position and head. Apparent integer thresholds calculated from variance are numerical estimates.
- test_quality has axes position, experiment, metric. Experiment zero stores native NLL, zero, one. Other slots are two independent replicates for each K in ascending order. Metrics are sampled minus native NLL, predictive TV and top-1 agreement. Replicates replay each trajectory through all layers, always starting with the clean prefix.
- results/costs.csv contains native-path resource estimates. Pair cost is the more expensive of two predictions, never their sum. The final sample median or p95 is computed on the log10 scale. Calibration uses one prediction per article. Tables include minimum storage for the recorded angle words and maps, with classical incremental and cold work itemized. Dense costs count MACs, diagonal counts scalar rescalings. Group statistics need maintenance. Recentring or a changed radius or bit width can entail a rebuild. Grouped-query sharing is not assumed after transformation.
- results/quality.csv gives paired article resampling and fixed K scenarios. Upper-limit flags use two separate marginal 95% percentile intervals. The separate exploratory results/joint.csv uses the largest absolute standardized deviation over all 54 TV and NLL means in 10,000 joint article resamples. It uses the original standard errors throughout. Conditional log costs multiply the clean path by K, without repricing the perturbed path. The structural floor applies to every retained lookup. The actual CPU multinomial replay is an optimistic ideal-readout proxy, with exact classical values, no QSVT or hardware noise. Its runtime is not used as quantum hardware time.
- results/paired_tail.csv reports the difference between two sample p95s. Negative values favor cap_tail. The primary reference cap_median has the same dense-map cap. Neither the p95 nor the best sampled K identifies a population optimum. Results are conditional on the long-document filter.
- results/variance.csv reports per-head normalized vector RMS constraints. These are different from the end prediction thresholds. results/integrity.csv keeps row failures visible. results/documents.csv contains the clustered inputs for both prediction and cost inference. results/hybrid.csv charges direct host work and quantum gates separately. results/legacy_* refers only to 11C.
- results/hindsight.csv gives a favorable exploratory lower envelope over three possible factorizations per row with free per-position selection of a fixed number of direct heads. It applies only to the recorded schedule. results/weight_grid.csv gives the decision boundary for 108 price scenarios.
- All calculations use the I/O assumptions in docs/PROOF.md. The front-end encoder analysis omits other decoder modules, fault-tolerant synthesis, routing, memory traffic, state reuse and physical time estimates.

Verify file integrity with python src/verify.py before recomputing. No network connection is required for the supplied analysis.
