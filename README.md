# quantum-transformer-qre

**A sourced, logical-level resource estimate of the single-layer quantum transformer, extended to next-token prediction.** Sane's independent track, part of the Phillip / Zitian / Sane collaboration.

## Limitations and classical simulability

The [six follow-up studies](experiments_5090.md) cover score-row constraints,
value cancellation and amplification, generation on Qwen and Gemma,
matched Guo blocks, classical sampling, and width and depth scaling.
The overview links to the methods, numerical checks, figures and data.

## Matched training on one RTX 5090

The [training experiments](training_5090/README.md) compare causal attention
rules trained from scratch on associative recall, counting and WikiText-103.
Each final checkpoint is evaluated under five attention rules.

The [tighter normalization study](tight_5090/README.md) varies input and
weight bounds separately and compares them with models trained at fixed
fractions of standard attention scores.

## Qwen3-4B-Base extension

The [RTX 5090 study](qwen_5090/README.md) adds a frozen 4B-parameter checkpoint to
the [held-out validation](qwen_5090/results/validation.md) and
[four-model comparisons](qwen_5090/results/comparisons.md). The original studies
below retain their cohorts and confidence intervals.

The [Gemma 4 E4B replication](gemma_5090/README.md) reuses the PG-19 books
and separates sliding-window from global layers.

## Phase 12 and paper preparation

Start with the [outline](docs/Quantum_Attention_Outline.md) and [evidence notes](docs/Quantum_Attention_Evidence.md). The [Phase 12 study](Phase12/README.md) covers the ideal query model, the fixed lookup schedule and diagnostics across three context lengths. The [held-out validation](Phase12/validation/README.md) uses 64 separate articles at 256 tokens. The [manuscript section](latex/sane_phase12.tex) combines both studies. Timing ratios in the planning notes remain provisional.

## Paper under study (version pin)

| | |
|---|---|
| Title | *Quantum Transformer: Accelerating model inference via quantum linear algebra* (v1/v2 title: *Quantum linear algebra is all you need for Transformer architectures*) |
| Authors | N. Guo, Z. Yu, M. Choi, Y. Han, A. Agrawal, K. Nakaji, A. Aspuru-Guzik, P. Rebentrost |
| Identifier | **arXiv:2402.16714v3 [quant-ph]**. The arXiv stamp reads 29 Oct 2025; the PDF is dated 30 Oct 2025. 45 pp. |
| PDF SHA-256 | `090c4d15034f3c80453e7c29854a6b871f55d5adad528ca4f29810eb54ebc9ec` |

The PDF is not committed, because the repo may be shared. Get it from arxiv.org/abs/2402.16714v3.

## Key findings (Scenario 2: N=2048, d=768, H=12, ε=1e-2; norm regime of the paper's Table S3)

1. **Cost of one output state |Transformer(S,j)⟩, with free QRAM (Track A0) and optimistic constants:**
   - 6.2×10¹¹ oracle calls, all of them controlled;
   - **4.9×10¹⁴ T gates**;
   - **≈95,000 logical qubits**;
   - 125-bit data precision, forced by the paper's ε⁸ error law (Eq. C.33).

   With fixed-point amplitude amplification this becomes 3.0×10¹⁸ T. With explicit QROM loading (Track B) it is 3.5×10¹⁷ T.
2. **Classical readout** (ℓ∞ tomography at 10% relative precision) multiplies the cost by 1.8×10⁷, giving 8.9×10²¹ T. The classical single-token, single-layer computation costs **9.0×10⁷ FLOPs**.
3. **No practical crossover.** The speed model is 10⁶ logical T/s against 10¹⁴ FLOP/s, with α_s=√N.
   - With readout, quantum wins only at N ≥ 2¹⁷².
   - For the state alone, quantum wins only at N ≥ 2¹²².
   - Under Track B there is no crossover for any N ≤ 2⁴⁰⁰.
   - The paper's own metric (oracle calls at unit cost against FLOPs) crosses at N = 2⁴².
4. **New observation (Prop. 1).** The paper's softmax scaling α₀ = α_s²α_w² forces ‖logit row‖₂ ≤ 1, so the quantum attention is within TV distance (e−1)/(√N−(e−1)) of uniform averaging (0.04 at N=2048). Reproducing a pretrained model's temperature costs e^{β/2}/√N amplification rounds, where β = α₀/√d_h. That is ~10⁵³ rounds in Scenario 2.
5. **The quoted classical baseline O(Nd²) is the wrong one.** Re-associating the products gives O(HNd + d²), which is also what the paper's own App. D.1 states.
6. **Next-token prediction in an L-layer LLM.**
   - *Measure-and-reload* costs (L−1)·N single-token runs plus tomography for prefill: 2×10²⁰ s against 4 ms classically, for L=12.
   - *Coherent stacking* needs ≈Q^L ≈ 10¹⁴¹ oracle calls and ~10¹² bits of precision, because the ε⁸ law nests.
7. **Physical layer (first pass).** Assume a surface code with p = 10⁻³, a 1 µs cycle and Litinski 2019 factories. Then one output state needs d = 43, about 7×10⁸ physical qubits and about 430 years, even with free QRAM. With readout this becomes ~8×10⁹ years. See `docs/05_physical_estimate.md`.

## Repository map

| Path | Content |
|---|---|
| `docs/01_io_contract.md` | Phase 1: version pin, classical tensor contract, input/encoding contract, every subnormalization factor, list of free assumptions, output and readout gap, multilayer analysis |
| `docs/02_algorithm_map.md` | Phase 2: stage-by-stage dataflow, primitive roles, AA round counts, schedule ambiguity, register layout, uncomputation points, Mermaid diagrams |
| `docs/03_resource_ledger.md` | Phase 3: row-by-row ledger (8 rows) with exact citations, U/U†/cU/cU† calls, qubits, glue gates, ε/norm dependence, closed forms |
| `docs/04_team_sync_brief.md` | Phase 5: top gotchas, a 28-item discrepancy checklist for Zitian, logical exports for the surface-code stage, sync agenda |
| `docs/05_physical_estimate.md` | Phase 6 (next step): first-pass surface-code mapping, i.e. code distance, physical qubits, magic-state factories and runtime |
| `src/physical.py`, `src/physical_benchmarks.py`, `src/test_physical.py` | Surface-code model (Fowler 2012 $p_L$, Litinski fast-block layout and 2019 factory table) and its tests |
| `src/estimator.py` | Parameterized estimator. The circuit tree tracks oracle calls by type, glue gates and depth. Tracks A0/A1/B; exact vs fixed-point AA; schedules A/B; paper vs faithful attention temperature; multilayer. |
| `src/test_estimator.py` | 29 tests (plus 6 in `test_physical.py`): polynomial-degree sufficiency (incl. Chebyshev validation of the erf bound), the Hadamard-product identity (C.4), Prop. 1, the exact LayerNorm subnormalization, bookkeeping, √N and d scaling laws, closed forms against the tree |
| `src/benchmarks.py` | Scenarios 1 and 2, L=12 projection, sensitivity sweeps (‖W‖_F/‖W‖₂, ε_tomo, T-rate), crossover search, figure |
| `src/make_latex_tables.py` | Writes `latex/tab_benchmarks.tex` from the estimator, so no number is hand-copied |
| `results/benchmark_tables.md`, `results/*.json`, `results/fig_wallclock_vs_N.png` | Generated outputs |
| `latex/main_sane_qre.tex` (+ `.pdf`) | Standalone report; compiles with zero errors and no undefined references |
| `latex/sec_sane_estimate.tex`, `latex/tab_resource_ledger.tex`, `latex/tab_benchmarks.tex` | Modular section and tables for the shared Overleaf project |
| `latex/overleaf_upload/` | The same files renamed for Overleaf: `sane_independent_qre.tex`, `sane_resource_table.tex`, `sane_benchmark_tables.tex`, `sane_fig_wallclock.png` |

## Quickstart

```bash
pip install numpy pytest matplotlib          # estimator itself is pure python
python -m pytest -q src/                      # 35 tests
python src/benchmarks.py                      # regenerates results/
python src/physical_benchmarks.py             # Phase 6 surface-code tables
python src/make_latex_tables.py               # regenerates latex/tab_benchmarks.tex
cd latex && pdflatex main_sane_qre && pdflatex main_sane_qre
```

```python
import sys; sys.path.insert(0, "src")
from estimator import Model, Norms, Precision, CostModel, estimate, summary_row
r = estimate(Model(N=2048, d=768, H=12), Norms(alpha_w=1.0), Precision(eps=1e-2, eps_tomo=0.1),
             CostModel(track="A0", aa_mode="exact", schedule="A"))
print(summary_row(r))
```

## Shared Overleaf project (synced)

The section is live in the shared Overleaf project. It compiles with 0 errors, 0 warnings and no overfull boxes.
- **Files added:** `sane_independent_qre.tex`, `sane_resource_table.tex`, `sane_benchmark_tables.tex`, `sane_physical_table.tex`.
- **Edits to `main.tex`:** three additive changes. Nothing written by Phillip or Zitian was changed or removed.
  1. `\usepackage{booktabs}` added to the preamble.
  2. A short pointer paragraph added at the end of Sane's "Current Work Status" subsection.
  3. `\input{sane_independent_qre}` added as a new top-level section just before `\end{document}`.
- **Not uploaded:** the wall-clock figure. Uploading a binary needs the file picker. The section skips the figure automatically if `sane_fig_wallclock.png` is missing.

Copies of the uploaded files are in `latex/overleaf_upload/`. To re-sync after regenerating tables, paste them over the Overleaf files with the same names.

The section needs only `amsmath`/`amssymb`. It falls back gracefully if `booktabs` or `graphicx` is missing. All of its macros use `\providecommand`, and its theorem environment has a unique name (`saneprop`), so it cannot clash with the shared preamble (which also loads `physics`).

## Tag legend used in all docs

- **[PAPER x]**: a statement in the paper, cited by Theorem, Lemma or Equation and PDF page.
- **[DERIVED]**: our own derivation.
- **[UNSPECIFIED IN PAPER]**: the paper leaves this open; we expose a knob with a conservative default.
- **[ASSUMED ORACLE / UNRESOLVED COST]**: counted by calls, never as gates.
- **[EXTERNAL]**: a constant from another paper. Verify these before publication: KLP tomography constant 36, Sachdeva–Vishnoi degree bound, Ross–Selinger rotation cost, Berry et al. QROM costs, Yoder–Low–Chuang fixed-point AA.

## Status and caveats

This is a first-round, algorithm-level estimate meant for comparison with Zitian's independent ledger. The conservative choices (fixed-point AA, paper-literal ancilla doubling, schedule B) and the optimistic ones (exact AA, schedule A, Track A0) are reported side by side. Physical-qubit and surface-code mapping is the next stage; see `docs/04_team_sync_brief.md` §3.

## Phases 9–11 research outputs

- Phase 9: `normalization_sensitivity/` and `docs/QC_HANDOFF_PHASE9_2026-12-19.md`.
- Phase 10: `classical_evaluation/`, `pretrained_evaluation/`, `scale_aware/` and `centered_key/`.
- Phase 11A–B: `matched_comparison/`. Phase 11C and 11D: `Phase11C/` and `Phase11D/`.
- The Overleaf summary is `latex/overleaf_upload/sane_phase9_11.tex`. Add `\input{sane_phase9_11}` to the shared document before `\end{document}`.
- Model weights, corpora, environments and caches are excluded. See each phase's README for reproduction and limitations.
