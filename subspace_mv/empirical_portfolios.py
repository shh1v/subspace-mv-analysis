"""The seven portfolio strategies compared in Chen & Yuan (2016), Section 3.2.

Strategies (task labels):
  A. Sample MV        : w = (1/gamma) S^{-1} mu_hat          (sample cov, ddof=1)
  B. Naive            : w = 1/N
  C. Subspace MV      : leading-d eigenportfolios of S_hat   (reuses portfolios.py)
  D. PJ  (Jorion 1986): Bayes-Stein three-component rule
  E. KZ  (Kan-Zhou 07): adjusted three-fund rule
  F. S&N (Tu-Zhou 11) : combination of unbiased sample MV and 1/N
  G. KZ&N(Tu-Zhou 11) : combination of KZ and 1/N

Covariance conventions (centralized in this module; see tests):
  S_{T-1} : ddof=1 sample covariance (Chen & Yuan's standard; divisor T-1).
  S_T     : maximum-likelihood sample covariance (divisor T) = (T-1)/T * S_{T-1}.
  S_tilde : (T-1)/(T-N-2) * S_{T-1}  ==  T/(T-N-2) * S_T   (the Jorion/Tu-Zhou
            unbiased-inverse scaling; requires T > N + 2).

gamma is the risk-aversion coefficient (default 3; see REPLICATION.md Section 3.2).

Incomplete beta note. SciPy's ``betainc(a, b, x)`` is the REGULARIZED incomplete
beta I_x(a,b). The KZ / Tu-Zhou formulas use the UNREGULARIZED incomplete beta
B_x(a,b) = I_x(a,b) * B(a,b); we multiply by ``beta(a, b)`` accordingly.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, beta as beta_fn

from subspace_mv.portfolios import (
    GAMMA_EMP,
    adaptive_subspace_mv,
    sample_moments,
    subspace_mv,
)

# Re-export the subspace rule so callers can use one import site.
__all__ = [
    "cov_ddof1",
    "cov_ml",
    "cov_tilde",
    "sample_mv",
    "naive_weights",
    "subspace_mv",
    "adaptive_subspace_mv",
    "jorion_pj",
    "kan_zhou",
    "tu_zhou_sn",
    "tu_zhou_kzn",
    "squared_sharpe_adjusted",
    "unregularized_incomplete_beta",
]


# --------------------------------------------------------------------------- #
# Covariance conventions
# --------------------------------------------------------------------------- #
def cov_ddof1(returns: np.ndarray) -> np.ndarray:
    """Standard sample covariance S_{T-1} (divisor T-1); Chen & Yuan's convention."""
    return np.atleast_2d(np.cov(returns, rowvar=False, ddof=1))


def cov_ml(returns: np.ndarray) -> np.ndarray:
    """Maximum-likelihood sample covariance S_T (divisor T) = (T-1)/T * S_{T-1}."""
    T = returns.shape[0]
    return (T - 1) / T * cov_ddof1(returns)


def cov_tilde(cov_s1: np.ndarray, T: int, N: int) -> np.ndarray:
    """Unbiased-inverse covariance S_tilde = (T-1)/(T-N-2) * S_{T-1}.

    Equivalently T/(T-N-2) * S_T. Requires T > N + 2 (else S_tilde is undefined /
    the covariance-inverse strategies are not applicable).
    """
    if T - N - 2 <= 0:
        raise ValueError(f"S_tilde undefined: need T>N+2 (T={T}, N={N}).")
    return (T - 1) / (T - N - 2) * cov_s1


# --------------------------------------------------------------------------- #
# A. Sample MV   /   B. Naive
# --------------------------------------------------------------------------- #
def sample_mv(mu_hat: np.ndarray, cov_s1: np.ndarray, gamma: float = GAMMA_EMP) -> np.ndarray:
    """Sample mean-variance w = (1/gamma) S^{-1} mu_hat.

    Uses the ddof=1 sample covariance; Moore-Penrose pseudoinverse when singular.
    """
    return np.linalg.pinv(cov_s1) @ mu_hat / gamma


def naive_weights(n_assets: int) -> np.ndarray:
    """Naive diversification w = 1/N."""
    return np.full(n_assets, 1.0 / n_assets)


# --------------------------------------------------------------------------- #
# Adjusted squared Sharpe estimator (Kan-Zhou 2007, Eq. 51) and incomplete beta
# --------------------------------------------------------------------------- #
def unregularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Unregularized incomplete beta B_x(a,b) = I_x(a,b) * B(a,b).

    SciPy's betainc is the regularized I_x(a,b); multiply by beta(a,b).
    """
    return float(betainc(a, b, x) * beta_fn(a, b))


def squared_sharpe_adjusted(psi_hat_sq: float, N: int, T: int) -> float:
    """Kan-Zhou (2007) Eq. 51 adjusted squared Sharpe estimator theta_a^2.

    theta_a^2 = ((T-N-1) psi^2 - (N-1))/T
              + 2 psi^{(N-1)} (1+psi^2)^{-(T-2)/2} / (T * B_x((N-1)/2,(T-N+1)/2)),
    with x = psi^2/(1+psi^2).

    Here psi_hat_sq is the plug-in squared Sharpe (mu_hat' S^{-1} mu_hat with the
    convention chosen by the caller). Used with both psi (centered/ex-ante slope)
    and theta (tangency squared Sharpe) depending on the formula; the functional
    form is identical, so this single routine serves both via its argument.
    """
    psi2 = psi_hat_sq
    x = psi2 / (1.0 + psi2)
    a = (N - 1) / 2.0
    b = (T - N + 1) / 2.0
    B_x = unregularized_incomplete_beta(a, b, x)
    term1 = ((T - N - 1) * psi2 - (N - 1)) / T
    # psi^{N-1} = (psi2)^{(N-1)/2}
    psi_pow = psi2 ** ((N - 1) / 2.0)
    term2 = 2.0 * psi_pow * (1.0 + psi2) ** (-(T - 2) / 2.0) / (T * B_x)
    return term1 + term2


# --------------------------------------------------------------------------- #
# D. PJ -- Jorion (1986) Bayes-Stein
# --------------------------------------------------------------------------- #
def jorion_pj(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> np.ndarray:
    """Jorion (1986) Bayes-Stein three-fund portfolio (task block D).

    S_tilde = T/(T-N-2) S_T = (T-1)/(T-N-2) S_{T-1}.
    mu_g   = (1' S_tilde^{-1} mu_hat)/(1' S_tilde^{-1} 1)
    q      = (mu_hat - mu_g 1)' S_tilde^{-1} (mu_hat - mu_g 1)
    v      = (N+2) / ((N+2) + T q)
    lam    = (N+2)/q
    mu_BS  = (1-v) mu_hat + v mu_g 1
    Sigma_BS = (1 + 1/(T+lam)) S_tilde
             + lam/(T(T+1+lam)) * 11'/(1' S_tilde^{-1} 1)
    w_PJ   = (1/gamma) Sigma_BS^{-1} mu_BS
    """
    S_tilde = cov_tilde(cov_s1, T, N)
    S_tilde_inv = np.linalg.inv(S_tilde)
    ones = np.ones(N)

    denom = ones @ S_tilde_inv @ ones
    mu_g = (ones @ S_tilde_inv @ mu_hat) / denom  # grand mean of min-var portfolio
    diff = mu_hat - mu_g * ones
    q = diff @ S_tilde_inv @ diff

    v = (N + 2) / ((N + 2) + T * q)
    lam = (N + 2) / q
    mu_bs = (1 - v) * mu_hat + v * mu_g * ones  # shrink mean toward grand mean

    sigma_bs = (1 + 1 / (T + lam)) * S_tilde + (
        lam / (T * (T + 1 + lam)) * np.outer(ones, ones) / denom
    )
    return np.linalg.solve(sigma_bs, mu_bs) / gamma


# --------------------------------------------------------------------------- #
# E. KZ -- Kan and Zhou (2007) three-fund
# --------------------------------------------------------------------------- #
def _kz_pieces(mu_hat, cov_s1, T, N):
    """Shared KZ quantities: S_T^{-1}, mu_g, psi_hat^2, eta, c3 (on the S_T convention)."""
    S_T = (T - 1) / T * cov_s1  # ML covariance
    S_T_inv = np.linalg.inv(S_T)
    ones = np.ones(N)
    mu_g = (ones @ S_T_inv @ mu_hat) / (ones @ S_T_inv @ ones)
    diff = mu_hat - mu_g * ones
    psi_hat_sq = diff @ S_T_inv @ diff  # centered squared Sharpe on S_T
    psi_a_sq = squared_sharpe_adjusted(psi_hat_sq, N, T)
    psi_a_sq = max(psi_a_sq, 0.0)  # numerical guard: squared Sharpe is nonnegative
    eta = psi_a_sq / (psi_a_sq + N / T)
    c3 = (T - N - 1) * (T - N - 4) / (T * (T - 2))
    return S_T_inv, mu_g, eta, c3, psi_hat_sq


def kan_zhou(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> np.ndarray:
    """Kan and Zhou (2007) adjusted three-fund rule (task block E).

    w_KZ = (c3/gamma) [ eta S_T^{-1} mu_hat + (1-eta) mu_g S_T^{-1} 1 ].
    """
    S_T_inv, mu_g, eta, c3, _ = _kz_pieces(mu_hat, cov_s1, T, N)
    ones = np.ones(N)
    w = eta * (S_T_inv @ mu_hat) + (1 - eta) * mu_g * (S_T_inv @ ones)
    return (c3 / gamma) * w


# --------------------------------------------------------------------------- #
# F. S&N -- Tu and Zhou (2011) sample-MV + naive combination
# --------------------------------------------------------------------------- #
def tu_zhou_sn(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> tuple[np.ndarray, float]:
    """Tu-Zhou (2011) S&N combination of the unbiased sample MV with 1/N (block F).

    w_bar = (1/gamma) S_tilde^{-1} mu_hat        (unbiased sample MV)
    theta_a^2 = adjusted squared Sharpe (KZ Eq. 51) on theta^2 = mu_hat' S_T^{-1} mu_hat
    c1  = 2(T-N-2) / ((T-N-1)(T-N-4))
    pi1 = w_N' S_T w_N - (2/gamma) w_N' mu_hat + theta_a^2/gamma^2
    pi2 = (c1-1) theta_a^2/gamma^2 + c1 N/(gamma^2 T)
    delta = pi1/(pi1+pi2)
    w_SN = (1-delta) w_N + delta w_bar

    Returns (weights, delta).
    """
    ones = np.ones(N)
    w_naive = naive_weights(N)
    S_tilde = cov_tilde(cov_s1, T, N)
    w_bar = np.linalg.solve(S_tilde, mu_hat) / gamma  # unbiased sample MV

    S_T = (T - 1) / T * cov_s1
    S_T_inv = np.linalg.inv(S_T)
    theta_sq = mu_hat @ S_T_inv @ mu_hat  # tangency squared Sharpe (S_T convention)
    theta_a_sq = max(squared_sharpe_adjusted(theta_sq, N, T), 0.0)

    # Tu-Zhou (2011) Eq. (10) / Chen-Yuan Appendix D coefficient. The task brief's
    # "c1 = 2(T-N-2)/((T-N-1)(T-N-4))" drops the (T-2) factor (an apparent typo):
    # the published c1 is (T-2)(T-N-2)/((T-N-1)(T-N-4)). We use the published form.
    c1 = (T - 2) * (T - N - 2) / ((T - N - 1) * (T - N - 4))
    pi1 = (
        w_naive @ S_T @ w_naive
        - 2 / gamma * (w_naive @ mu_hat)
        + theta_a_sq / gamma**2
    )
    pi2 = (c1 - 1) * theta_a_sq / gamma**2 + c1 * N / (gamma**2 * T)
    delta = pi1 / (pi1 + pi2)
    w = (1 - delta) * w_naive + delta * w_bar
    return w, float(delta)


# --------------------------------------------------------------------------- #
# G. KZ&N -- Tu and Zhou (2011) KZ + naive combination
# --------------------------------------------------------------------------- #
def tu_zhou_kzn(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> tuple[np.ndarray, float]:
    """Tu-Zhou (2011) KZ&N combination of the KZ rule with 1/N (task block G).

    Uses Tu-Zhou (2011) Eqs. (13)-(14) for pi13 and pi3, with the same adjusted
    squared Sharpe, eta, mu_g and S_T (ML) convention as the KZ rule:

      pi1  = w_N' S_T w_N - (2/gamma) w_N' mu_hat + theta_a^2/gamma^2
      pi13 = theta_a^2/gamma^2 - (1/gamma) w_N' mu_hat
           + (T-N-1)(T-N-4)/(gamma(T-2)(T-N-2)) [ eta w_N' mu_hat + (1-eta) mu_g w_N' 1 ]
           - (T-N-1)(T-N-4)/(gamma^2(T-2)(T-N-2)) [ eta mu_hat' S_tilde^{-1} mu_hat
                                                    + (1-eta) mu_g mu_hat' S_tilde^{-1} 1 ]
      pi3  = theta_a^2/gamma^2
           - (T-N-1)(T-N-4)/(gamma^2(T-2)(T-N-2)) ( theta_a^2 - (N/T) eta )
      delta_k = (pi1 - pi13)/(pi1 - 2 pi13 + pi3)
      w_KZN   = (1-delta_k) w_N + delta_k w_KZ

    Returns (weights, delta_k).
    """
    ones = np.ones(N)
    w_naive = naive_weights(N)

    S_T = (T - 1) / T * cov_s1
    S_T_inv = np.linalg.inv(S_T)
    mu_g = (ones @ S_T_inv @ mu_hat) / (ones @ S_T_inv @ ones)
    diff = mu_hat - mu_g * ones
    psi_hat_sq = diff @ S_T_inv @ diff
    eta = max(squared_sharpe_adjusted(psi_hat_sq, N, T), 0.0)
    eta = eta / (eta + N / T)

    theta_sq = mu_hat @ S_T_inv @ mu_hat
    theta_a_sq = max(squared_sharpe_adjusted(theta_sq, N, T), 0.0)

    # S_tilde appears in pi13's quadratic terms (Tu-Zhou use their S_tilde ~ Eq. 13).
    S_tilde = cov_tilde(cov_s1, T, N)
    S_tilde_inv = np.linalg.inv(S_tilde)

    k = (T - N - 1) * (T - N - 4) / ((T - 2) * (T - N - 2))  # shared coefficient

    pi1 = (
        w_naive @ S_T @ w_naive
        - 2 / gamma * (w_naive @ mu_hat)
        + theta_a_sq / gamma**2
    )
    pi13 = (
        theta_a_sq / gamma**2
        - 1 / gamma * (w_naive @ mu_hat)
        + k / gamma * (eta * (w_naive @ mu_hat) + (1 - eta) * mu_g * (w_naive @ ones))
        - k / gamma**2
        * (eta * (mu_hat @ S_tilde_inv @ mu_hat) + (1 - eta) * mu_g * (mu_hat @ S_tilde_inv @ ones))
    )
    pi3 = theta_a_sq / gamma**2 - k / gamma**2 * (theta_a_sq - (N / T) * eta)

    delta_k = (pi1 - pi13) / (pi1 - 2 * pi13 + pi3)
    w_kz = kan_zhou(mu_hat, cov_s1, T, N, gamma=gamma)
    w = (1 - delta_k) * w_naive + delta_k * w_kz
    return w, float(delta_k)
