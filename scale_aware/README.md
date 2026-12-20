# Phase 10A–10C · Scale-aware softmax

Start with [the research report](docs/11_scale_aware.md). The main figures are [scale and cost](results/scale_and_cost.pdf) and [input access](results/access_comparison.pdf).

This package estimates preparation of one square-root softmax attention row. It uses the Phase 9 checkpoints and document anchors. All captured rows are available locally for offline replay. Results are conditional oracle budgets and numerical polynomial checks. They do not include a complete quantum circuit, gate synthesis, hardware runtime or a demonstrated prediction-equivalent speedup.

## Reproduce

Run from this directory using the two existing environments. These commands regenerate the current Phase 10 outputs in place. Copy this folder first to retain a separate run. They never update earlier project results.

~~~bash
./reproduce.sh                 # existing measurements, all cost tables, plots, checks and unit tests
./reproduce.sh --recapture     # also replay both pretrained checkpoints with Phase 9 assets
~~~

The default ML_PY is the Phase 8 environment with PyTorch, NumPy, transformers, pyarrow and mpmath. SCI_PY defaults to the local analytics environment with NumPy, SciPy, pandas and matplotlib. Override either variable if needed. No network is needed when the models, anchors and dataset are present. The optional recapture requires both checkpoint files, their verified manifests and the original Phase 9 paired results. The ordinary run uses the stored rows. The original resource estimator is imported only to reuse its QROM lookup model. The separate legacy regression suite can be run in an environment with NumPy and pytest.

~~~bash
python -m pytest -q -p no:cacheprovider ../src/test_estimator.py ../src/test_physical.py
~~~

## Where to look

| Item | Contents |
|---|---|
| src/capture.py | Replays actual model trajectories, checks held-out losses and records query/key bounds |
| src/scale_cost.py | Taylor, Chebyshev, Jackson-extension and amplification budgets in log space |
| src/study.py | Measured and synthetic sweeps |
| src/operating_points.py and src/smooth.py | Entry promises, partition function lower bounds and a bounded continuation |
| src/access.py | Conditional A0, A1 and B input-loading sensitivity for the Frobenius route |
| src/verify_polys.py and src/local_check.py | Actual row replay, grid LP fits and multiprecision LCU checks |
| results/rows_*.csv and results/checks_*.json | Captured inputs and reproduction checks for 63,360 last-query rows |
| results/resource_summary.csv | 1,032 groups across measured access models, temperatures, lengths and row error budgets |
| results/operating_points.csv and results/bounded_extension.csv | N=256 comparison using either measured Z or analytic lower bounds |
| results/useful_costs.csv.gz | 56,160 baseline row/route records at N=256, epsilon=0.001, selected temperatures |
| results/synthetic_stress.csv | 600 rank-one synthetic scale/length/error/route settings |
| results/access_sensitivity.csv | Frobenius data access scenarios for 256 by 769 augmented inputs and 769 by 64 head weights |
| results/row_replay_checks.csv, local_lcu_checks.csv, jackson_checks.csv, polynomial_checks.csv | Numerical checks with distinct targets and error metrics |
| results/tests.log and results/legacy_tests.log | Phase 10 and original project regression tests |

## Reading a cost row

Each measured record identifies model, context, intervention, document, layer and head. The rows in the two checkpoints share 20 documents. They are dependent observations. The native, near, intermediate, mid and useful conditions are genuine independent forward passes with scalar attention multipliers. FF and SS are per-head norm interventions. For GPT-2 Small at N=64 and 512 the first useful wide-grid t was already 1, so the native entry serves both roles. N=1024 is only a native stress case. The N=2048 results are synthetic.

The quantity called scale is the coefficient B of a signal bounded in the relevant norm. For shifted rows, logZ refers to the correspondingly shifted score. All logZ fields use the natural logarithm. Columns with log10 in their names use base 10. L counts forward plus inverse uses including the first preparation. The known schedule assumes exact amplitudes and phase matching. The fixed schedule uses a lower bound and a failure amplitude of epsilon/4. The label observed uses measured Z to study instance dependence. The label lower_bound removes the need to know Z, while still assuming access to the given scales and entry promises. Reference success values are before polynomial and synthesis imperfections. The suffixes p50, p95 and max refer to descriptive quantiles over heads, layers and documents, taken on the indicated scale. For log10_success, max is the best probability. The log10_sum_rows_by_doc field aggregates isolated row workloads and cannot be used as full decoder cost.

Matrix S and matrix F entries price calls to a matrix score encoding. The row L2 entries assume a separate target-row encoding. The overlap and range entries price direct diagonal calls. Query units differ. Workspace estimates cover the chosen polynomial block only. The poly_abs_bits field is the ceiling of minus log2 of the scalar target tolerance. It is not an estimate of bits stored per input word. Large query counts are evaluated analytically without allocating giant polynomials or circuits.

The file manifest.json records the delivered snapshot. Test logs and generated plots can have different hashes after rerunning due to timing or metadata.
