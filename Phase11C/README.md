# Phase 11C · Calibration of centered attention encodings

The main deliverable is Phase11C.html. It works offline and includes a selector with 24 cost scenarios. Its tables are also available in results. This package is an additive companion to the local quantum-transformer-qre repository. It carries no weights, corpus text, token sequences or credentials. The source Mac was read-only. No prior experiment was changed.

## Recompute from the delivered observations

Run the following commands in this folder with Python 3.12, NumPy and pandas. The optional JavaScript check uses Node 24. The report is the narrative for the delivered sample. Its numeric tables are generated, while the interpretive text is specific to this snapshot.

~~~bash
python analyze.py
python build_report.py
python check_study.py
node verify_panel.js
~~~

The supplied raw files are results/records.json for the primary experiment and results/native.json for a post hoc native control. No checkpoint is needed for these four commands. The 12 checks cover ranks, pairing, circuit counts, error budgets, and preservation of failed experimental criteria. The Node harness checks all 24 JavaScript selector paths with a minimal document object. A standalone SVG render was inspected. A full Chromium render was unavailable in the delivery environment.

## Recompute from the original local checkpoints

Use a separate working copy for a fresh run. Place the unpacked folder as Phase11C in the original repository root. The scripts import the original matched_comparison/cross_family, centered_key and scale_aware implementations. They require the earlier local assets, including the 11B input IDs, anchors, policy lock, checksums, WikiText and CNN/DailyMail files. Those assets are already in the original project. The model process used PyTorch 2.7.1, Transformers 4.51.3, NumPy, tokenizers and PyArrow on CPU with four torch threads. Run from the repository root.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export QC11C_OUTPUT="$PWD/phase11c_replay"
pretrained_evaluation/.venv/bin/python Phase11C/phase11c.py
pretrained_evaluation/.venv/bin/python Phase11C/native_control.py
python Phase11C/analyze.py
~~~

The two model processes produce new raw records without editing earlier results. In a normal writable environment leave QC_NO_RPC unset. This run set QC_NO_RPC=1 to suppress import-time temporary-code generation in an unused distributed RPC module on the read-only Mac. The replacement explicitly fails if RPC is called. The model computation used local eager attention, and matched unmodified native log probabilities on the first four items of every model. QC_STDOUT=1 was used for in-memory export with a hash check. Leave it unset to write results normally.

## Study design

- Calibration used the original 32 WikiText examples and all 256 prefix positions. Seeds are fixed. No new news text enters fitting. A fresh sample of 64 CNN/DailyMail articles was selected with seed 20261223 and checked against all 11B article hashes and old news document IDs. One common English-word boundary per article is matched across tokenizers. A single NLL observation per article and a bias toward long texts limit generalization.
- The primary frozen choices at t=0.925 and the classical Top-k alternatives are inherited from 11B. The working limits are +0.10 nat and mean predictive TV 0.05. The t=1 control was added after observing the Pythia mean miss. It reuses the original fitted maps and ranking. No test optimization. The 95% intervals are descriptive marginal percentile intervals based on 10,000 document resamples.
- For column math see the report. The code uses row vectors with uY and vX and checks XY-transpose equals identity. The transform is a classical reparameterization of available query and key data. It is not applied as a nonunitary gate. The previously implemented 10D unitary encodes normalized inner products. The upper bound and group lower bound need no complete score scan for a new query with its transformed key cache in place. Full scores in the evaluation are validation references. For exact per-row access, the matching direct baseline is essential.
- At each head the minimum calibration median log cost selects base, diagonal or full balanced. Heads are then ranked by their calibration median under this choice. Each hybrid row replaces the first r of that fixed ranking with direct state preparation. All tables report the cost of the loader component for one final-position state per query head, summed in linear units in log space. Counts are sufficient estimates for the stated schedule. They are neither gate lower bounds nor full inference costs. The native score reference is FP32. Quantum budgets are conditional on real inner products of the captured FP32 vectors. One row precision gate fails and remains visible.
- The weighted score scale and lower bound for every head were recomputed. Focus heads underwent a rounded-diagonal replay and signed-tree state check. Six full-width signal lists were generated and counted, not simulated as full state vectors. Neither QSVT phase synthesis nor sampling was executed for 11C. The host timings describe four resident samples and 17 rounds per method. The append microbenchmark reuses prepared group means and bit widths. Costs for maintenance, scheduling and hardware I/O remain additional.
- The first pass encountered NumPy matmul warnings in CPU microbenchmarks. The delivered pass uses explicit contractions for those NumPy paths and treats RuntimeWarning as an error. Rows, quality, hybrid, head selection and sample identifiers from the two passes had identical serialized checksums. The timing numbers come only from the clean pass.

## File map

| File under results | Content |
|---|---|
| anchors.csv | Row ID, shared character boundary, SHA-256 of each held-out article |
| heads.csv | Per-head calibration log cost medians, policy and fixed rank |
| rows.csv, cost_summary.csv | Per-article loader diagnostics, paired improvements and high cost tail |
| quality.csv, quality_summary.csv | Full-vocabulary next token comparisons and uncertainty |
| hybrid.csv, hybrid_summary.csv | Fixed direct-route subsets, separate quantum and classical charges |
| native.csv, native_summary.csv | Supplementary native temperature prices using frozen selections |
| encoding.csv, circuits.csv | Rounded projection errors and six controlled signal gate counts |
| timings.csv | Standalone CPU microseconds per focus row |
| precision_summary.csv | FP32 versus FP64 row diagnostics, including the Pythia failure |
| integrity.csv, checks.log | Numerical checks and test run |

In hybrid_summary.csv blank log10_remaining_ccx means zero remaining loader CCX. Direct gate counts still apply. The 1,024 MAC group term per remaining row assumes cached means. Full matrices are stored in FP64 and each dense-map pair occupies 64 KiB. SmolLM2 is charged per query head without assuming key-transform reuse across its grouped queries.

## Next study

Keep these 64 articles out of further confirmation. Optimize the calibration objective for upper-tail cost under explicit cache storage and update limits. Evaluate on new article IDs, at longer contexts, with multiple target positions within articles and clustered uncertainty. Keep an exact native comparator and a fully direct comparator. Quantify readout before any hardware crossover claim.
