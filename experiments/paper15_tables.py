#!/usr/bin/env python3
"""
Lattice tables of "The N_esc Recipe" (Paper 15), Section 4.3: Tables 1, 2 and 4.

Written after the paper from its Section 4.3 and Appendix A. Free scalar on a
1+1D chain with Dirichlet ends (K_ii = 2 + m_i^2, K_i,i+-1 = -1), half-chain
bipartition, Gaussian covariances X = K^(-1/2)/2 and P = K^(1/2)/2, entropy from
the symplectic eigenvalues nu^2 = eig(X_A P_A).

  Table 1  Compton wavepacket (Protocol A): m = 0.05, sigma_c = 20, N = 1200
  Table 2  single-site mass insertion (Protocol B): m_pert^2 = 1, N = 800
  Table 4  moment inequality for Protocol B, N = 800

Region A is the right half of the chain. A distance d1 from the cut means the
d1-th site of A, and the first moment uses the same distance (1, 2, 3, ...).

Table 3 is not covered here.

Usage:  python3 paper15_tables.py [1] [2] [4]   # all three by default
Needs numpy and scipy, CPU only.
"""

import sys
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh, eigvalsh


def modes(N, m2):
    """Frequencies and mode matrix of K for site-dependent mass-squared m2."""
    K = np.diag(2.0 + m2) - np.eye(N, k=1) - np.eye(N, k=-1)
    w2, U = eigh(K)
    return np.sqrt(w2), U


def covariances(w, U):
    return (U / w) @ U.T / 2.0, (U * w) @ U.T / 2.0


def entropy(XA, PA):
    """Entropy of a Gaussian state from its reduced covariances."""
    L = np.linalg.cholesky(XA)
    nu = np.sqrt(np.clip(eigvalsh(L.T @ PA @ L), 0.25, None))
    nu = nu[nu > 0.5 + 1e-12]
    a, b = nu + 0.5, nu - 0.5
    return float(np.sum(a * np.log(a) - b * np.log(b)))


def energy_density(X, P, m2):
    """<T00(i)> = (<pi_i^2> + <(phi_{i+1} - phi_i)^2> + m_i^2 <phi_i^2>) / 2."""
    x = np.append(np.diag(X), 0.0)
    cross = np.append(np.diag(X, 1), 0.0)
    return 0.5 * (np.diag(P) + x[1:] + x[:-1] - 2.0 * cross + m2 * x[:-1])


@lru_cache(maxsize=None)
def massless_vacuum(N):
    m2 = np.zeros(N)
    X, P = covariances(*modes(N, m2))
    cut = N // 2
    return X, P, energy_density(X, P, m2), entropy(X[cut:, cut:], P[cut:, cut:])


@lru_cache(maxsize=None)
def mass_insertion(N, d1, m2_pert):
    """Protocol B. Returns dS, dE_A and the first moment of dT00 over A."""
    _, _, t_vac, s_vac = massless_vacuum(N)
    cut = N // 2
    m2 = np.zeros(N)
    m2[cut + d1 - 1] = m2_pert
    X, P = covariances(*modes(N, m2))
    dt = (energy_density(X, P, m2) - t_vac)[cut:]
    dS = entropy(X[cut:, cut:], P[cut:, cut:]) - s_vac
    return dS, dt.sum(), np.arange(1, N - cut + 1) @ dt


def table1(N=1200, m=0.05):
    sigma, cut = 1.0 / m, N // 2
    m2 = np.full(N, m * m)
    w, U = modes(N, m2)
    X, P = covariances(w, U)
    s_vac = entropy(X[cut:, cut:], P[cut:, cut:])
    t_vac = energy_density(X, P, m2)
    print(f"\nTable 1. Compton wavepacket, N={N}, m={m}, sigma_c={sigma:g}")
    print(f"{'d1':>5}{'dS_EE':>9}{'dE_A':>9}{'2pi(d1+3s)dE_A':>17}{'dS/bound':>10}")
    for d1 in (20, 40, 80, 100, 200, 300):
        f = np.exp(-(np.arange(N) - (cut + d1 - 1)) ** 2 / (4.0 * sigma**2))
        c = U.T @ (f / np.linalg.norm(f))
        g, h = U @ (c / np.sqrt(w)) / np.sqrt(2), U @ (c * np.sqrt(w)) / np.sqrt(2)
        Xp, Pp = X + 2.0 * np.outer(g, g), P + 2.0 * np.outer(h, h)
        dS = entropy(Xp[cut:, cut:], Pp[cut:, cut:]) - s_vac
        dE = (energy_density(Xp, Pp, m2) - t_vac)[cut:].sum()
        bound = 2.0 * np.pi * (d1 + 3.0 * sigma) * dE
        print(f"{d1:>5}{dS:>9.3f}{dE:>9.3f}{bound:>17.2f}{dS / bound:>10.3f}", flush=True)


def table2(N=800):
    print(f"\nTable 2. Mass insertion, m_pert^2=1, N={N}")
    print(f"{'d1':>5}{'dS_EE':>9}{'dE_A':>9}{'2pi d1 dE_A':>13}{'ratio':>10}")
    for d1 in (5, 10, 20, 40, 80, 160):
        dS, dE, _ = mass_insertion(N, d1, 1.0)
        bound = 2.0 * np.pi * d1 * dE
        print(f"{d1:>5}{dS:>9.3f}{dE:>9.3f}{bound:>13.2f}{dS / bound:>10.4f}", flush=True)


def table4(N=800):
    print(f"\nTable 4. Moment inequality, m_pert^2=1, N={N}")
    print(f"{'d1':>5}{'int x dT00':>12}{'d1 int dT00':>13}{'ratio':>8}")
    for d1 in (5, 10, 20, 40, 80, 160):
        _, dE, moment = mass_insertion(N, d1, 1.0)
        print(f"{d1:>5}{moment:>12.3f}{d1 * dE:>13.3f}{moment / (d1 * dE):>8.3f}", flush=True)


if __name__ == "__main__":
    tables = {"1": table1, "2": table2, "4": table4}
    for name in sys.argv[1:] or tables:
        tables[name]()
