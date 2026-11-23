"""
physical.py — first-pass surface-code (physical-level) mapping of the logical ledger.

Takes the logical exports of `estimator.py` (peak logical qubits Q, T-count N_T, T-depth D_T) and returns
code distance, physical qubits (data/routing blocks + magic-state factories), and wall-clock runtime.

Model (all choices explicit; every constant is a knob):
  * Logical error per patch per logical cycle (d code cycles):  p_L(d) = A (p/p_th)^((d+1)/2)
        [EXTERNAL Fowler, Mariantoni, Martinis, Cleland PRA 86, 032324 (2012) heuristic; A=0.1, p_th=1e-2]
  * Data block: Litinski "fast block" layout, tiles = 2Q + sqrt(8Q) + 1, each tile ~ 2 d^2 physical qubits
        [EXTERNAL Litinski, Quantum 3, 128 (2019) "A Game of Surface Codes", Sec. 3]
  * One T gate (P_pi/8 rotation) consumes one magic state and takes 1 logical cycle (d code cycles).
  * Magic-state factories: menu from [EXTERNAL Litinski, Quantum 3, 205 (2019) "Magic state distillation:
        not as costly as you think", Table 1]. Choose the cheapest factory (qubit-cycles per output) whose
        output error satisfies N_T * p_out <= budget_T.
  * Runtime = max(T-depth limited:  D_T * d cycles ,  factory limited: N_T * cycles_f / (n_f * outputs_f)).
        n_f is chosen so that factories keep up with the average T demand N_T / (D_T * d) per cycle.
  * Code distance: smallest odd d with  tiles * (runtime_cycles / d) * p_L(d) <= budget_mem.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Factory:
    name: str
    p_phys: float
    p_out: float
    qubits: int
    cycles: float
    outputs: int = 1

    @property
    def qubit_cycles_per_output(self) -> float:
        return self.qubits * self.cycles / self.outputs


# [EXTERNAL Litinski 2019, Quantum 3, 205, Table 1] (p_phys, p_out, physical qubits, code cycles, outputs)
FACTORIES: List[Factory] = [
    Factory("(15-to-1)_{7,3,3}", 1e-4, 4.4e-8, 810, 18.1),
    Factory("(15-to-1)_{9,3,3}", 1e-4, 9.3e-10, 1150, 18.1),
    Factory("(15-to-1)_{11,5,5}", 1e-4, 1.9e-11, 2070, 30.0),
    Factory("(15-to-1)^4_{9,3,3} x (20-to-4)_{15,7,9}", 1e-4, 2.4e-15, 16400, 90.3, 4),
    Factory("(15-to-1)^4_{9,3,3} x (15-to-1)_{25,9,9}", 1e-4, 6.3e-25, 18600, 67.8),
    Factory("(15-to-1)_{17,7,7}", 1e-3, 4.5e-8, 4620, 42.6),
    Factory("(15-to-1)^6_{11,5,5} x (15-to-1)_{25,11,11}", 1e-3, 2.7e-12, 30700, 82.5),
    Factory("(15-to-1)^6_{13,5,5} x (15-to-1)_{29,11,13}", 1e-3, 3.3e-14, 39100, 97.5),
    Factory("(15-to-1)^6_{17,7,7} x (15-to-1)_{41,17,17}", 1e-3, 4.5e-20, 73400, 128.0),
]


@dataclass
class PhysParams:
    p: float = 1e-3              # physical error rate
    p_th: float = 1e-2           # threshold
    A: float = 0.1               # prefactor
    cycle_s: float = 1e-6        # surface-code cycle time
    budget_total: float = 0.01   # total failure probability for one run
    frac_T: float = 0.5          # share of the budget given to magic states (rest to memory/routing)


@dataclass
class PhysResult:
    d: int
    tiles: int
    data_qubits: int
    factory: Optional[str]
    n_factories: int
    factory_qubits: int
    physical_qubits: int
    runtime_cycles: float
    runtime_s: float
    p_fail_T: float
    p_fail_mem: float
    feasible: bool
    note: str = ""

    def as_dict(self) -> Dict:
        return self.__dict__.copy()


def p_logical(d: int, pp: PhysParams) -> float:
    return pp.A * (pp.p / pp.p_th) ** ((d + 1) / 2)


def tiles_fast_block(Q: int) -> int:
    return int(math.ceil(2 * Q + math.sqrt(8 * Q) + 1))


def choose_factory(N_T: float, pp: PhysParams) -> Optional[Factory]:
    budget = pp.budget_total * pp.frac_T
    ok = [f for f in FACTORIES if abs(f.p_phys - pp.p) / pp.p < 1e-9 and N_T * f.p_out <= budget]
    if not ok:
        return None
    return min(ok, key=lambda f: f.qubit_cycles_per_output)


def map_to_surface_code(Q: int, N_T: float, D_T: float, pp: PhysParams = PhysParams()) -> PhysResult:
    """Q = peak logical qubits, N_T = T-count, D_T = T-depth (upper bound from estimator)."""
    tiles = tiles_fast_block(Q)
    f = choose_factory(N_T, pp)
    note = ""
    feasible = True
    if f is None:
        # best available factory for this p, flagged infeasible (deeper distillation needed)
        cands = [x for x in FACTORIES if abs(x.p_phys - pp.p) / pp.p < 1e-9]
        f = min(cands, key=lambda x: x.p_out)
        feasible = False
        note = (f"no tabulated factory reaches N_T*p_out <= {pp.budget_total * pp.frac_T:g}; "
                f"using lowest-error one (p_out={f.p_out:g}); a third distillation level is required")
    mem_budget = pp.budget_total * (1 - pp.frac_T)
    D_T = max(1.0, min(D_T, N_T))
    for d in range(3, 201, 2):
        demand_per_cycle = N_T / (D_T * d)                   # T states needed per code cycle
        n_f = max(1, int(math.ceil(demand_per_cycle * f.cycles / f.outputs)))
        runtime = max(D_T * d, N_T * f.cycles / (n_f * f.outputs))
        p_mem = tiles * (runtime / d) * p_logical(d, pp)
        if p_mem <= mem_budget:
            data_q = tiles * 2 * d * d
            fq = n_f * f.qubits
            return PhysResult(d=d, tiles=tiles, data_qubits=data_q, factory=f.name, n_factories=n_f,
                              factory_qubits=fq, physical_qubits=data_q + fq, runtime_cycles=runtime,
                              runtime_s=runtime * pp.cycle_s, p_fail_T=N_T * f.p_out, p_fail_mem=p_mem,
                              feasible=feasible, note=note)
    raise RuntimeError("no distance <= 199 meets the memory budget")


def fmt_time(s: float) -> str:
    if s < 60:
        return f"{s:.3g} s"
    if s < 86400:
        return f"{s / 3600:.3g} h"
    if s < 3.15e7:
        return f"{s / 86400:.3g} days"
    return f"{s / 3.156e7:.3g} years"
