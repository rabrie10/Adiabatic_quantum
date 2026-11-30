"""Correctness checks for src/aqc.py.  Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import aqc  # noqa: E402


def test_bit_convention_matches_assignment_example():
    # S = {1,3,2}: x = 010 and its complement 101 are the optimal solutions.
    S = (1, 3, 2)
    labels = aqc.bitstring_labels(3)
    assert sorted(labels[j] for j in aqc.optimal_indices(S)) == ["010", "101"]
    # z = diag(1,0): the first basis vector (index 0) has every x_k = 1
    assert labels[0] == "111" and labels[-1] == "000"


def test_final_hamiltonian_is_diagonal_with_classical_costs():
    S = (5, 8, 3, 9, 4, 7)
    Hf = aqc.final_hamiltonian(S)
    assert np.allclose(Hf, np.diag(np.diag(Hf)))
    assert np.allclose(np.diag(Hf), aqc.cost_values(S))


def test_initial_state_is_ground_state_of_Hi():
    n = 4
    Hi, psi = aqc.initial_hamiltonian(n), aqc.initial_state(n)
    assert np.allclose(Hi @ psi, -n * psi)
    assert np.isclose(np.linalg.eigvalsh(Hi)[0], -n)


def test_schedule_endpoints():
    assert aqc.schedule(0.0, 7.0) == pytest.approx(0.0)
    assert aqc.schedule(7.0, 7.0) == pytest.approx(1.0)
    assert aqc.schedule(3.5, 7.0) == pytest.approx(0.5)


def test_step_propagator_matches_expm():
    H = aqc.hamiltonian(0.3, aqc.initial_hamiltonian(3), aqc.final_hamiltonian((1, 3, 2)))
    assert np.allclose(aqc.step_propagator(H, 0.07), expm(-1j * H * 0.07))


def test_evolution_is_unitary_and_symmetric():
    S = (1, 3, 2)
    r = aqc.evolve(S, T=3.0, n_steps=300)
    assert np.isclose(np.linalg.norm(r.psi), 1.0)
    # complement symmetry: P(x) == P(complement of x)
    assert np.allclose(r.probabilities, r.probabilities[::-1])


def test_hamiltonians_commute_with_global_flip():
    S = (2, 5, 7, 8)
    P = aqc.flip_all(len(S))
    for H in (aqc.initial_hamiltonian(len(S)), aqc.final_hamiltonian(S)):
        assert np.allclose(P @ H, H @ P)


def test_slow_anneal_finds_optimum():
    r = aqc.evolve((1, 3, 2), T=20.0, n_steps=2000)
    assert aqc.success_probability(r) > 0.999


def test_odd_total_has_nonzero_minimum_and_is_found():
    # C = 7 is odd, so no perfect partition exists: best is {4} | {1, 2}, F = 1.
    S = (1, 2, 4)
    Hf = aqc.final_hamiltonian(S)
    assert np.isclose(np.linalg.eigvalsh(Hf)[0], 1.0)
    labels = aqc.bitstring_labels(3)
    assert sorted(labels[j] for j in aqc.optimal_indices(S)) == ["001", "110"]
    r = aqc.evolve(S, T=20.0, n_steps=2000)
    assert aqc.success_probability(r) > 0.999
