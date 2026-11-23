"""Tests for the surface-code mapping (src/physical.py)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from physical import (PhysParams, FACTORIES, p_logical, tiles_fast_block, choose_factory,  # noqa: E402
                      map_to_surface_code)


def test_logical_error_decreases_with_distance():
    pp = PhysParams()
    assert p_logical(25, pp) < p_logical(23, pp) < p_logical(3, pp)
    assert math.isclose(p_logical(3, pp), 0.1 * 0.1 ** 2)


def test_factory_table_consistency():
    for f in FACTORIES:
        assert 0 < f.p_out < f.p_phys and f.qubits > 0 and f.cycles > 0


def test_factory_choice_meets_budget_and_is_cheapest():
    pp = PhysParams(p=1e-3)
    f = choose_factory(1e9, pp)
    assert f is not None and 1e9 * f.p_out <= pp.budget_total * pp.frac_T
    ok = [x for x in FACTORIES if x.p_phys == 1e-3 and 1e9 * x.p_out <= pp.budget_total * pp.frac_T]
    assert f.qubit_cycles_per_output == min(x.qubit_cycles_per_output for x in ok)
    assert choose_factory(1e30, pp) is None


def test_small_instance_is_sane():
    r = map_to_surface_code(Q=100, N_T=1e8, D_T=1e7, pp=PhysParams())
    assert 11 <= r.d <= 31 and r.feasible
    assert r.p_fail_mem <= 0.005 and r.p_fail_T <= 0.005
    assert r.physical_qubits == r.data_qubits + r.factory_qubits
    assert r.tiles == tiles_fast_block(100)


def test_monotone_in_problem_size():
    a = map_to_surface_code(Q=1000, N_T=1e10, D_T=1e9)
    b = map_to_surface_code(Q=100000, N_T=1e14, D_T=1e13)
    assert b.d >= a.d and b.physical_qubits > a.physical_qubits and b.runtime_s > a.runtime_s


def test_better_hardware_helps():
    a = map_to_surface_code(Q=1000, N_T=1e12, D_T=1e11, pp=PhysParams(p=1e-3))
    b = map_to_surface_code(Q=1000, N_T=1e12, D_T=1e11, pp=PhysParams(p=1e-4))
    assert b.d < a.d and b.physical_qubits < a.physical_qubits
