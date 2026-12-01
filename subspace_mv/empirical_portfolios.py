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
    "theta_squared_adjusted",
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


def theta_squared_adjusted(theta_hat_sq: float, N: int, T: int) -> float:
    """Chen-Yuan (2016) Appendix D adjusted squared Sharpe estimator theta_tilde^2.

    theta_tilde^2 = ((T-N-2) theta^2 - N)/T
                  + 2 theta^N (1+theta^2)^{-(T-2)/2}
                    / ( T * B_x(N/2, (T-N-2)/2) ),
    with x = theta^2/(1+theta^2) and theta^2 = Ehat' Sigma_hat^{-1} Ehat using the
    ddof=1 sample covariance (Appendix D convention).

    B_x is the UNREGULARIZED incomplete beta. This is the exact estimator printed
    in Chen & Yuan's Appendix D (S&N rule); it is their reparametrization of the
    Kan-Zhou (2007) Eq. (51) bias correction.
    """
    th2 = theta_hat_sq
    x = th2 / (1.0 + th2)
    a = N / 2.0
    b = (T - N - 2) / 2.0
    B_x = unregularized_incomplete_beta(a, b, x)
    term1 = ((T - N - 2) * th2 - N) / T
    theta_pow = th2 ** (N / 2.0)  # theta^N = (theta^2)^{N/2}
    term2 = 2.0 * theta_pow * (1.0 + th2) ** (-(T - 2) / 2.0) / (T * B_x)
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
    """Shared KZ quantities per Chen & Yuan (2016) Appendix D.

    Uses the ddof=1 sample covariance Sigma_hat (= cov_s1) throughout, the RAW
    (unadjusted) psi^2 in eta, and the Appendix-D scaling kappa = (T-N-2)/(T-1).

        Ehat_g = (1' Sigma_hat^{-1} Ehat) / (1' Sigma_hat^{-1} 1)
        psi^2  = (Ehat - Ehat_g 1)' Sigma_hat^{-1} (Ehat - Ehat_g 1)
        eta    = psi^2 / (psi^2 + N/T)
        kappa  = (T - N - 2) / (T - 1)
    Returns (Sigma_hat_inv, Ehat_g, eta, kappa, psi^2).
    """
    sigma_hat = np.atleast_2d(cov_s1)  # ddof=1 sample covariance (Appendix D)
    sigma_inv = np.linalg.inv(sigma_hat)
    ones = np.ones(N)
    mu_g = (ones @ sigma_inv @ mu_hat) / (ones @ sigma_inv @ ones)
    diff = mu_hat - mu_g * ones
    psi_hat_sq = diff @ sigma_inv @ diff  # centered squared Sharpe on Sigma_hat
    eta = psi_hat_sq / (psi_hat_sq + N / T)  # RAW psi^2 (no bias adjustment here)
    kappa = (T - N - 2) / (T - 1)
    return sigma_inv, mu_g, eta, kappa, psi_hat_sq


def kan_zhou(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> np.ndarray:
    """Kan and Zhou (2007) three-fund rule, Chen & Yuan (2016) Appendix D form.

    w_KZ = (1/gamma) * (T-N-2)/(T-1)
             * [ eta Sigma_hat^{-1} Ehat + (1-eta) Ehat_g Sigma_hat^{-1} 1 ],
    with Sigma_hat the ddof=1 sample covariance and eta on the raw psi^2.

    Note: Chen & Yuan Appendix D prints the prefactor as (1/gamma)(T-N-2)/(gamma(T-1)),
    whose second gamma is an apparent typo -- a portfolio weight scales as 1/gamma,
    and Kan-Zhou (2007) Eq. (68) carries a single 1/gamma. We use kappa/gamma with
    kappa = (T-N-2)/(T-1), so weights scale as 1/gamma (Sharpe is gamma-invariant).
    """
    sigma_inv, mu_g, eta, kappa, _ = _kz_pieces(mu_hat, cov_s1, T, N)
    ones = np.ones(N)
    w = eta * (sigma_inv @ mu_hat) + (1 - eta) * mu_g * (sigma_inv @ ones)
    return (kappa / gamma) * w


# --------------------------------------------------------------------------- #
# F. S&N -- Tu and Zhou (2011) sample-MV + naive combination
# --------------------------------------------------------------------------- #
def tu_zhou_sn(
    mu_hat: np.ndarray, cov_s1: np.ndarray, T: int, N: int, gamma: float = GAMMA_EMP
) -> tuple[np.ndarray, float]:
    """Tu-Zhou (2011) S&N combination, Chen & Yuan (2016) Appendix D form (block F).

    Sigma_hat = cov_s1 (ddof=1). w_mv = (1/gamma) Sigma_hat^{-1} Ehat.
    w_bar = (T-N-2)/(T-1) * w_mv = (1/gamma) Sigma_tilde^{-1} Ehat  (unbiased MV).
    theta^2 = Ehat' Sigma_hat^{-1} Ehat;  theta_tilde^2 = adjusted (Appendix D).
    c1 = (T-2)(T-N-2) / ((T-N-1)(T-N-4))
    pi1 = w_e' Sigma_hat w_e - (2/gamma) w_e' Ehat + theta_tilde^2/gamma^2
    pi2 = (c1-1) theta_tilde^2/gamma^2 + c1 N/(gamma^2 T)
    delta = pi1/(pi1+pi2);  w_SN = (1-delta) w_e + delta w_bar.

    Returns (weights, delta).
    """
    ones = np.ones(N)
    w_naive = naive_weights(N)
    sigma_hat = np.atleast_2d(cov_s1)  # ddof=1 sample covariance (Appendix D)
    sigma_inv = np.linalg.inv(sigma_hat)
    # Unbiased sample MV: (T-N-2)/(T-1) * (1/gamma) Sigma_hat^{-1} Ehat.
    w_mv = (sigma_inv @ mu_hat) / gamma
    w_bar = (T - N - 2) / (T - 1) * w_mv

    theta_sq = mu_hat @ sigma_inv @ mu_hat  # tangency squared Sharpe (ddof=1 cov)
    theta_a_sq = max(theta_squared_adjusted(theta_sq, N, T), 0.0)

    c1 = (T - 2) * (T - N - 2) / ((T - N - 1) * (T - N - 4))
    pi1 = (
        w_naive @ sigma_hat @ w_naive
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
    """Tu-Zhou (2011) KZ&N combination, Chen & Yuan (2016) Appendix D form (block G).

    Uses the ddof=1 covariance Sigma_hat throughout, the RAW-psi^2 eta and Ehat_g
    from the KZ rule, the adjusted theta_tilde^2, and Sigma_tilde in pi13's
    quadratic terms. With k = (T-N-1)(T-N-4)/((T-2)(T-N-2)):

      pi1  = w_e' Sigma_hat w_e - (2/gamma) w_e' Ehat + theta_tilde^2/gamma^2
      pi13 = theta_tilde^2/gamma^2 - (1/gamma) w_e' Ehat
           + (k/gamma) [ eta w_e' Ehat + (1-eta) Ehat_g w_e' 1 ]
           - (k/gamma^2) [ eta Ehat' Sigma_tilde^{-1} Ehat
                           + (1-eta) Ehat_g Ehat' Sigma_tilde^{-1} 1 ]
      pi3  = theta_tilde^2/gamma^2 - (k/gamma^2) ( theta_tilde^2 - (N/T) eta )
      delta_k = (pi1 - pi13)/(pi1 - 2 pi13 + pi3)
      w_KZN   = (1-delta_k) w_e + delta_k w_KZ

    Returns (weights, delta_k).
    """
    ones = np.ones(N)
    w_naive = naive_weights(N)
    sigma_hat = np.atleast_2d(cov_s1)  # ddof=1 (Appendix D)
    sigma_inv = np.linalg.inv(sigma_hat)
    S_tilde = cov_tilde(cov_s1, T, N)
    S_tilde_inv = np.linalg.inv(S_tilde)

    # Reuse the KZ pieces: Ehat_g and eta on the RAW psi^2, ddof=1 covariance.
    _, mu_g, eta, _, _ = _kz_pieces(mu_hat, cov_s1, T, N)
    theta_sq = mu_hat @ sigma_inv @ mu_hat
    theta_a_sq = max(theta_squared_adjusted(theta_sq, N, T), 0.0)

    k = (T - N - 1) * (T - N - 4) / ((T - 2) * (T - N - 2))  # shared coefficient

    pi1 = (
        w_naive @ sigma_hat @ w_naive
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
