# Phase 6: First-pass surface-code mapping (next step after the logical ledger)

This takes the logical exports of Phases 3–4 (`results/logical_exports.json`) and maps them to physical qubits and wall-clock runtime on a surface-code machine.
- Code: `src/physical.py`, `src/physical_benchmarks.py`
- Tests: `src/test_physical.py`
- Full table: `results/physical_tables.md`

This is a *first pass*: every modeling choice below is a knob that Zitian and I should agree on before we quote numbers.

## 1. Model

| Ingredient | Choice | Source |
|---|---|---|
| Logical error per patch per logical cycle | $p_L(d)=0.1\,(p/0.01)^{(d+1)/2}$ | [EXTERNAL] Fowler et al., PRA 86, 032324 (2012) heuristic |
| Data / routing layout | Litinski "fast block": $2Q+\sqrt{8Q}+1$ tiles, each $\approx2d^2$ physical qubits | [EXTERNAL] Litinski, Quantum 3, 128 (2019) |
| T gate | one $P_{\pi/8}$ rotation per magic state, 1 logical cycle ($d$ code cycles) | same |
| Magic-state factories | the cheapest entry (qubit-cycles per output) of Litinski's Table 1 with $N_T\,p_{out}\le$ 0.5% | [EXTERNAL] Litinski, Quantum 3, 205 (2019) |
| Factory count | enough to match the average demand $N_T/(D_T d)$ states per cycle | [DERIVED] |
| Runtime | $\max(D_T\cdot d,\ N_T\,c_f/n_f)$ code cycles | [DERIVED]. $D_T$ is the estimator's T-depth **upper bound** (rotations fully sequential). |
| Distance $d$ | smallest odd $d$ with tiles × (runtime/$d$) × $p_L\le$ 0.5% | [DERIVED] |
| Hardware | $p\in\{10^{-3},10^{-4}\}$, 1 µs cycle | assumption |

## 2. Results (Scenario 2: GPT-2-small dimensions, optimistic constants, one output state)

| ε | Track | $p$ | $d$ | Factories (Litinski 2019) | Physical qubits | Runtime, 1 state | Runtime incl. readout (×1.8e7) |
|---|---|---|---|---|---|---|---|
| 1e-2 | A0 (free QRAM) | 1e-3 | 43 | 5 × (15-to-1)⁶₁₇,₇,₇×(15-to-1)₄₁,₁₇,₁₇ | **7.1×10⁸** | **428 years** | 7.9×10⁹ years |
| 1e-2 | A0 | 1e-4 | 21 | 5 × (15-to-1)⁴₉,₃,₃×(15-to-1)₂₅,₉,₉ | 1.7×10⁸ | 209 years | 3.8×10⁹ years |
| 1e-2 | B (explicit QROM) | 1e-3 | 45† | 61 | 9.1×10⁸ | 2.4×10⁴ years | 4.3×10¹¹ years |
| 1e-3 | A0 | 1e-3 | 43 | 4 | 8.3×10⁸ | 1.2×10³ years | 2.2×10¹⁰ years |

† The magic-state error budget cannot be met by any tabulated two-level factory, so a third level would be needed.

Scenario 1 (toy, N=128, d=256), A0, optimistic: 3.6×10⁸–5.7×10⁸ physical qubits and **16–40 years** per output state at $p=10^{-3}$. For comparison, the classical computation takes about a microsecond.

## 3. Reading the numbers

1. **Runtime is T-depth limited, not factory limited, in Track A0.** Only 4–6 factories are needed. Two things would cut it:
   - a smarter scheduler, since our $D_T$ assumes fully sequential rotations and the true T-depth could be lower by up to the parallelism of the Hadamard copies;
   - faster cycles.

   Even a 10³× reduction leaves months per *state*, and the readout factor ×1.8×10⁷ still applies (or that many machines in parallel).
2. **Track B is factory limited.** About 60–110 factories, because each $U_S$ call is a ~10⁵-Toffoli QROM lookup.
3. **About 10⁸–10⁹ physical qubits** for $10^5$ logical qubits at $d\approx43$. Most of these sit in data/routing tiles; factories are under 0.5%. The ancilla-reuse optimization flagged in `02_algorithm_map.md` §5 (up to ~16× fewer logical qubits) is the biggest lever on space.
4. **No reasonable hardware assumption rescues the single-token, single-layer task.** It would need ~10¹⁰ s of machine time against ~10⁻⁶ s on a GPU.

## 4. Items to agree with Zitian before quoting
- $p$, cycle time, and the $p_L$ prefactor and threshold. A 0.03 prefactor or a 1% threshold shifts $d$ by ±2.
- Layout: fast block vs compact block (1.5Q+3 tiles, slower).
- Whether to use the T-depth upper bound or a scheduled T-depth (needs a gate-level scheduler for the Hadamard-copy parallelism).
- Third-level distillation for runs with $N_T\gtrsim10^{17}$ (Track B, conservative).
- Whether readout copies run on parallel machines (space ×1.8e7) or sequentially (time ×1.8e7).
