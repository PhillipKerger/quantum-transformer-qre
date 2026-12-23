# Phase 11D fixed schedule at head width 128

These are conditional counts for one query head and one new token. They extend the
[Phase 11D ledger](../Phase11D/docs/PROOF.md) to the 128-dimensional keys,
queries and values in Qwen3-4B-Base. The cached vectors are already available
classically, with scores scaled by $1/\sqrt{128}$. The counts assume a nonzero
signal, separate preparations for each draw, no fusion across query heads
sharing keys and values, and free preprocessing for the quantum loader.

| N | Signal floor S (CCX) | Loader floor C per state (CCX) | Direct gates | Direct host ops | Vector ops A | 435C (CCX) | 435C / A |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 13,056 | 450,976 | 509 | 70,647 | 132,222 | 196,174,560 | 1,483.68 |
| 512 | 21,824 | 749,088 | 1,021 | 141,815 | 264,574 | 325,853,280 | 1,231.61 |
| 1,024 | 38,624 | 1,320,288 | 2,045 | 284,663 | 529,278 | 574,325,280 | 1,085.11 |

The state comparison uses one probability-amplitude state and a direct
preparation with $N-1$ rotations and $N-2$ CNOTs. The vector comparison
assumes 435 independent preparations to estimate one weighted value vector.
The 435 factor illustrates the experimental budget. Prediction quality is
tested separately. CCX and scalar operations have different costs, so their
count ratio cannot predict runtime on a GPU or a quantum computer.

## Derivation

* The [SelectSwap planner](../centered_key/src/oracle.py) uses one radius
  table and seven direction tables with sizes $N,N,2N,4N,8N,16N,32N,64N$.
  At a minimum of 26 bits and at most 512 clean lookup work wires, the swap
  width is at most 16. Each table of size $J$ costs at least $J/4-8$ CCX for
  lookup and inverse, hence at least $32N-64$ CCX per complete signal.
  The tighter $S$ minimizes each table separately at 26 bits. Increasing
  precision cannot lower the cost for a given swap width or add feasible widths.
* Retain the [fixed amplification rule](../Phase11D/src/floors.py) at
  $\varepsilon=10^{-3}$ with amplitude parameter at most $(1-\varepsilon/4)/2$.
  It requires at least 17 blocks, each with at least one ordinary or inverse
  signal and one controlled signal. Control adds $2\cdot8\cdot26=416$ CCX,
  giving $C=17(2S+416)$. This floor makes no claim that 26 bits suffice for an
  individual row. It requires neither a fitted angle budget nor a measured
  polynomial degree.
* At width $d$, each scaled dot product costs $2d$ scalar operations.
  Stable softmax adds $5N-2$ operations, and the value sum adds $d(2N-1)$,
  so $A=(4d+5)N-d-2=517N-130$. Direct state preparation uses
  $(2d+4)N-1$ host operations before the same tree and transform costs as
  Phase 11D.

Run `python qwen_5090/floors_qwen.py --results qwen_5090/results` from the
repository root. The generated `floors.csv` keeps the original columns and
adds `head_width`. The inherited `universal_signal_ccx` column applies only
to this specified loader. The tests reproduce every published width-64
row before checking the eight-table width-128 calculation.
