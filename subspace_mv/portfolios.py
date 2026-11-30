"""Portfolio rules, Sharpe evaluation, and the corrected Bai-Ng criterion.

All weight formulas use the risk-aversion coefficient gamma. Sharpe ratios are
scale-invariant in gamma, but holdings and turnover are not, so gamma is an
explicit, documented parameter (default GAMMA = 1.0; see REPLICATION.md).
"""

from __future__ import annotations

import numpy as np

GAMMA = 1.0  # documented default risk-aversion coefficient (Section 3.1 simulations)
GAMMA_EMP = 3.0  # Section 3.2 empirical baseline (Kan-Zhou / Tu-Zhou convention)


def sample_moments(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and ddof=1 sample covariance of a (T, N) return panel."""
    mu_hat = returns.mean(axis=0)
    sigma_hat = np.cov(returns, rowvar=False, ddof=1)  # ddof=1 per the paper
    sigma_hat = np.atleast_2d(sigma_hat)
    return mu_hat, sigma_hat


def population_markowitz(mu: np.ndarray, Sigma: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Oracle Markowitz portfolio w* = Sigma^{-1} mu / gamma (Eq. 2, true moments)."""
    return np.linalg.solve(Sigma, mu) / gamma


def sample_markowitz(
    mu_hat: np.ndarray, sigma_hat: np.ndarray, gamma: float = GAMMA
) -> np.ndarray:
    """Sample Markowitz w = Sigma_hat^+ mu_hat / gamma (Moore-Penrose pseudoinverse)."""
    return np.linalg.pinv(sigma_hat) @ mu_hat / gamma


def naive(n_assets: int) -> np.ndarray:
    """Naive diversification: equal weights 1/N (one-dimensional subspace span{1})."""
    return np.full(n_assets, 1.0 / n_assets)


def _eigh_descending(sigma_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues/vectors of a symmetric matrix, sorted in descending eigenvalue order."""
    vals, vecs = np.linalg.eigh(sigma_hat)  # ascending, numerically stable for symmetric
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def subspace_mv(
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    d: int,
    gamma: float = GAMMA,
    eig: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Estimated subspace MV portfolio in the leading d eigenvectors of Sigma_hat.

    w_d = (1/gamma) sum_{k=1..d} (g_k^T mu_hat / lambda_k) g_k   (Section 1 / Eq. 6).

    Pass precomputed ``eig = (vals, vecs)`` (descending) to avoid recomputation.
    """
    vals, vecs = _eigh_descending(sigma_hat) if eig is None else eig
    g = vecs[:, :d]  # (N, d) leading eigenvectors
    lam = vals[:d]  # (d,) leading eigenvalues
    coeffs = (g.T @ mu_hat) / lam  # (d,) = g_k^T mu_hat / lambda_k
    return (g @ coeffs) / gamma


def bai_ng_criterion(
    sigma_hat: np.ndarray, n_obs: int, k_max: int = 8
) -> np.ndarray:
    """Corrected Bai-Ng ICp1 values for k = 1..k_max (Eq. 10 with the printed typo fixed).

    IC(k) = log( sum_{j>k} lambda_j ) + k (N+T)/(NT) * log( NT/(N+T) ).

    The residual term sums the *discarded* eigenvalues (not squared). N is the
    matrix dimension (number of assets); n_obs is the estimation window T.
    Returns an array of length k_max, indexed so entry i corresponds to k = i+1.
    """
    vals, _ = _eigh_descending(sigma_hat)
    return _ic_values(vals, sigma_hat.shape[0], n_obs, k_max)


def _ic_values(eigvals_desc: np.ndarray, n_assets: int, n_obs: int, k_max: int) -> np.ndarray:
    """Compute corrected Bai-Ng ICp1 for k = 1..k_max from descending eigenvalues."""
    N, T = n_assets, n_obs
    penalty_unit = (N + T) / (N * T) * np.log(N * T / (N + T))  # ICp1 penalty scale
    ks = np.arange(1, k_max + 1)
    # Residual = sum of discarded eigenvalues (indices k, k+1, ... in 0-based order).
    # Guard tiny/negative residuals (numerical) with a small floor before log.
    residuals = np.array([eigvals_desc[k:].sum() for k in ks])
    residuals = np.clip(residuals, 1e-300, None)
    return np.log(residuals) + ks * penalty_unit


def estimate_num_factors(
    sigma_hat: np.ndarray, n_obs: int, k_max: int = 8
) -> tuple[int, np.ndarray]:
    """Estimate d via the corrected Bai-Ng ICp1 criterion over k = 1..k_max.

    Returns (d_hat, ic_values). N is the matrix dimension; n_obs is T.
    """
    ic = bai_ng_criterion(sigma_hat, n_obs, k_max=k_max)
    d_hat = int(np.argmin(ic) + 1)  # k ranges 1..k_max
    return d_hat, ic


def adaptive_subspace_mv(
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    n_obs: int,
    gamma: float = GAMMA,
    k_max: int = 8,
) -> tuple[np.ndarray, int]:
    """Subspace MV portfolio with d chosen by the corrected Bai-Ng criterion."""
    d_hat, _ = estimate_num_factors(sigma_hat, n_obs, k_max=k_max)
    w = subspace_mv(mu_hat, sigma_hat, d_hat, gamma=gamma)
    return w, d_hat


def sharpe_ratio(w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> float:
    """Population Sharpe ratio s(w) = w^T mu / sqrt(w^T Sigma w) (Eq. 3 definition).

    Evaluated on the *true* population moments, not in-sample moments.
    """
    num = float(w @ mu)
    var = float(w @ Sigma @ w)
    if var <= 0:
        return 0.0
    return num / np.sqrt(var)
