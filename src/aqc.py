"""Simulation of adiabatic quantum computing for the number partitioning problem.

Units: hbar = 1. All operators act on n qubits, i.e. on C^(2^n).

Conventions (following the assignment text):
  * z = [[1, 0], [0, 0]] replaces the bit x_k, so the k-th Kronecker factor
    (1, 0)^T means x_k = 1 and (0, 1)^T means x_k = 0.  Basis state index j
    therefore does *not* equal the binary number x_1 x_2 ... x_n; it equals its
    bitwise complement.  `bitstrings(n)` returns the correct x for every index,
    read directly off the diagonals of the Z_k operators, so no manual bit
    juggling is needed anywhere else.
  * Qubit 1 is the left-most (first) factor of the Kronecker product.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce

import numpy as np

I2 = np.eye(2)
Z_HAT = np.array([[1.0, 0.0], [0.0, 0.0]])  # projector onto x_k = 1
X_HAT = np.array([[0.0, 1.0], [1.0, 0.0]])  # Pauli sigma_x


# ----------------------------------------------------------------------------
# Operators and states
# ----------------------------------------------------------------------------
def embed(single: np.ndarray, k: int, n: int) -> np.ndarray:
    """I2 x ... x single x ... x I2 with `single` as factor k (0-based)."""
    factors = [I2] * n
    factors[k] = single
    return reduce(np.kron, factors)


def z_diagonals(n: int) -> np.ndarray:
    """Diagonals of Z_1..Z_n, shape (n, 2^n). Entry [k, j] = x_k of state j."""
    return np.array([np.diag(embed(Z_HAT, k, n)) for k in range(n)])


def bitstrings(n: int) -> np.ndarray:
    """Bit assignment x of every basis state, shape (2^n, n), dtype int."""
    return z_diagonals(n).T.astype(int)


def bitstring_labels(n: int) -> list[str]:
    return ["".join(map(str, x)) for x in bitstrings(n)]


def final_hamiltonian(S) -> np.ndarray:
    """H_f = (C*I - 2 sum_k s_k Z_k)^2  (diagonal in the computational basis)."""
    S = np.asarray(S, dtype=float)
    n = len(S)
    C = S.sum()
    inner = C * np.eye(2**n) - 2.0 * sum(S[k] * embed(Z_HAT, k, n) for k in range(n))
    return inner @ inner


def initial_hamiltonian(n: int) -> np.ndarray:
    """H_i = -sum_k X_k."""
    return -sum(embed(X_HAT, k, n) for k in range(n))


def initial_state(n: int) -> np.ndarray:
    """|Psi_i> = |chi_->>^{(x) n} = (1,...,1)^T / sqrt(2^n)."""
    return np.ones(2**n, dtype=complex) / np.sqrt(2**n)


def schedule(t, T: float):
    """Control function s(t) = (1 - cos(pi t / T)) / 2."""
    return 0.5 * (1.0 - np.cos(np.pi * np.asarray(t) / T))


def hamiltonian(s: float, Hi: np.ndarray, Hf: np.ndarray) -> np.ndarray:
    return (1.0 - s) * Hi + s * Hf


# ----------------------------------------------------------------------------
# Classical reference solution
# ----------------------------------------------------------------------------
def cost_values(S) -> np.ndarray:
    """F(x) = (C - 2 sum_k x_k s_k)^2 for every basis state (classical)."""
    S = np.asarray(S, dtype=float)
    x = bitstrings(len(S))
    return (S.sum() - 2.0 * x @ S) ** 2


def optimal_indices(S) -> np.ndarray:
    F = cost_values(S)
    return np.flatnonzero(np.isclose(F, F.min()))


# ----------------------------------------------------------------------------
# Time evolution
# ----------------------------------------------------------------------------
def step_propagator(H: np.ndarray, dt: float) -> np.ndarray:
    """exp(-i H dt) for Hermitian H via its spectral decomposition."""
    E, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * E * dt)) @ V.conj().T


@dataclass
class EvolutionResult:
    S: tuple
    T: float
    n_steps: int
    psi: np.ndarray                       # final state
    probabilities: np.ndarray             # |<x|psi(T)>|^2
    t: np.ndarray = field(default=None)   # recorded times (optional)
    ground_overlap: np.ndarray = field(default=None)  # P(lowest d sym. levels)


def evolve(S, T: float, n_steps: int, record_every: int = 0) -> EvolutionResult:
    """Propagate |Psi_i> from t=0 to t=T.

    Each step uses the exponential midpoint rule (lowest-order Magnus
    expansion, second-order accurate)
        psi(t + dt) = exp(-i H(t + dt/2) dt) psi(t),
    which is unitary, with local error O(dt^3) and global error O(dt^2).

    If record_every > 0 the population of the *instantaneous* ground space of
    H(t) is stored every `record_every` steps.
    """
    S = tuple(S)
    n = len(S)
    Hi, Hf = initial_hamiltonian(n), final_hamiltonian(S)
    psi = initial_state(n)
    dt = T / n_steps

    rec_t, rec_g = [], []
    # Diagnostics are computed in the symmetric sector (where psi lives), as
    # the population of its d lowest levels, d = number of optimal partitions.
    # This matches the gap definition in `minimum_gap`.
    B = symmetric_basis(n) if record_every else None
    d = optimal_pairs(S) if record_every else None

    def record(t):
        H = hamiltonian(schedule(t, T), Hi, Hf)
        _, V = np.linalg.eigh(B.T @ H @ B)
        rec_t.append(t)
        rec_g.append(np.sum(np.abs(V[:, :d].conj().T @ (B.T @ psi)) ** 2))

    if record_every:
        record(0.0)
    for m in range(n_steps):
        t_mid = (m + 0.5) * dt
        psi = step_propagator(hamiltonian(schedule(t_mid, T), Hi, Hf), dt) @ psi
        if record_every and ((m + 1) % record_every == 0 or m == n_steps - 1):
            record((m + 1) * dt)

    arr = lambda a: np.array(a) if record_every else None
    return EvolutionResult(S, T, n_steps, psi, np.abs(psi) ** 2,
                           arr(rec_t), arr(rec_g))


def success_probability(result: EvolutionResult) -> float:
    """Total probability of measuring an optimal bitstring."""
    return float(result.probabilities[optimal_indices(result.S)].sum())


# ----------------------------------------------------------------------------
# Spectrum and the symmetric (complement-invariant) sector
# ----------------------------------------------------------------------------
def flip_all(n: int) -> np.ndarray:
    """P = X (x) X (x) ... (x) X: maps a bitstring to its complement."""
    return reduce(np.kron, [X_HAT] * n)


def symmetric_basis(n: int) -> np.ndarray:
    """Orthonormal basis (columns) of the +1 eigenspace of P.

    Both H_i and H_f commute with P, and |Psi_i> has P = +1, so the exact
    dynamics never leaves this 2^(n-1)-dimensional subspace.
    """
    dim = 2**n
    cols = []
    for j in range(dim):
        jc = dim - 1 - j  # index of the complementary bitstring
        if j < jc:
            v = np.zeros(dim)
            v[j] = v[jc] = 1 / np.sqrt(2)
            cols.append(v)
    return np.array(cols).T


def spectrum(S, s_values, sector: str = "symmetric", n_levels: int | None = None):
    """Eigenvalues of H(s) along s; sector in {"full", "symmetric"}."""
    n = len(S)
    Hi, Hf = initial_hamiltonian(n), final_hamiltonian(S)
    B = symmetric_basis(n) if sector == "symmetric" else np.eye(2**n)
    Hi_r, Hf_r = B.T @ Hi @ B, B.T @ Hf @ B
    levels = np.array([np.linalg.eigvalsh(hamiltonian(s, Hi_r, Hf_r)) for s in s_values])
    return levels if n_levels is None else levels[:, :n_levels]


def optimal_pairs(S) -> int:
    """Number of distinct optimal partitions (bitstring/complement pairs)."""
    return len(optimal_indices(S)) // 2


def minimum_gap(S, n_s: int = 2001):
    """Minimum gap protecting the optimal subspace, in the symmetric sector.

    With d distinct optimal partitions, the d lowest symmetric levels merge at
    s = 1 and any state in that d-dimensional space is an optimal answer.
    Leaking from E_0 into E_1..E_{d-1} is therefore harmless; the dangerous
    transitions are into level d. This function returns the gap from the
    ground state, E_d - E_0. Once E_1..E_{d-1} hold population, the stricter
    gap E_d - E_{d-1} also matters (see run_experiments.py).
    For d = 1 both are the usual E_1 - E_0.
    Returns (gap_min, s_at_min, s_grid, gap_curve).
    """
    d = optimal_pairs(S)
    s = np.linspace(0, 1, n_s)
    E = spectrum(S, s, "symmetric", n_levels=d + 1)
    gap = E[:, d] - E[:, 0]
    k = int(np.argmin(gap))
    return float(gap[k]), float(s[k]), s, gap
