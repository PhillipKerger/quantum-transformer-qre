# Phase 10D · Centered-key diagonal oracle

Start with [the audit](docs/12_centered_key_audit.md) and [the comparison figure](results/oracle_audit.pdf). This directory is additive. Its only external project dependencies are frozen earlier-phase inputs and helpers.

## Reproduce

From this directory, the default command regenerates numerical summaries, circuit checks, timing and graphics from saved measurements. The second command also replays both locally stored checkpoints and regenerates the measurements. Each command writes only within this package. Preserve a copy if retaining the exact delivered files matters.

~~~bash
./reproduce.sh
./reproduce.sh --recapture
~~~

ML_PY defaults to ../pretrained_evaluation/.venv/bin/python for the multiprecision check and optional capture. SCI_PY defaults to /Users/sanewu/analytics/.venv/bin/python for NumPy, pandas, SciPy and matplotlib. Both are overridable environment variables. The recapture requires the Phase 8 assets and anchors, Phase 9 adapter, GPT-2 assets and Phase 10C control rows. The offline sample includes 20 original and 20 new article IDs with tokenizer hashes, plus compact Q/K examples. No remote download runs.

## Circuit interface

The QASM files are unitary circuits without measurements. The first log2(N) wires hold the key index in most-significant-bit-first order, followed by log2(d) feature wires, a norm flag and clean lookup work. The last two wires of the controlled variant are external control and clean AND scratch. Index superpositions can be supplied before the circuit. The signal block projects the feature and norm flag onto zero. Control zero should act as identity. A five-bit toy angle table is intended to keep the simulation tractable. Use the 26-bit ledger for full-size estimates. See results/toy_verification.json for the toy vectors, center, unitary counts and rounding error. The simulator uses the emitted elementary gate list before serialization. No hardware backend is required.

| Source | Purpose |
|---|---|
| src/collect.py | Capture Q/K statistics, matched replay, disjoint holdout and causality checks |
| src/oracle.py | Signed angle tree, Gray-code synthesis, reversible QROM, simulation, OpenQASM serialization |
| src/resources.py | Approximation, amplitude amplification and loading costs using Phase 10C numerical helpers |
| src/study.py | Aggregate row budgets, cache writes and 32-step append trajectories |
| src/check_circuit.py and src/high_precision.py | Small coherent circuits, signed full-size loaders and multiprecision spot checks |
| src/baseline.py | Same-output direct state preparation, gate-list compilation and CPU microbenchmarks |
| src/test_oracle.py and src/figure.py | Automated tests and figure generation |

Names ending in log10 denote decimal logarithms. logZ is a natural logarithm. Counts labeled p50 and p95 summarize head, layer and document observations. The main gate table uses select512, which caps temporary lookup work at 512 wires and uses 441 wires including index, feature, flag and controls. The select row minimizes lookup CCX within the design family without a workspace cap. The per-row archive priced_rows.csv.gz uses the uncapped select convention. The qram sensitivity treats coherent word reads as externally supplied. Timings, compressed-file metadata and PDFs can differ on rerun. manifest.json is the integrity record for the delivered snapshot.
