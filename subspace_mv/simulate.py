"""Three-factor return model and population moments (Chen & Yuan 2016, Section 3.1).

Return model (Eq. 8):

    r_t = alpha + B f_t + eps_t,

where f_t ~ N(mu_f, Sigma_f) are the three calibrated factors, B holds the
per-asset loadings, eps_t ~ N(0, Sigma_eps) is diagonal idiosyncratic noise, and
alpha is the per-asset Jensen's pricing error (Eq. 9: E_j = alpha_j + sum_k b_jk mu_k^f).

Population moments implied by the model:

    mu    = alpha + B mu_f            (Eq. 9)
    Sigma = B Sigma_f B^T + Sigma_eps (Eq. 8 covariance structure; alpha affects
                                       only the mean, not the covariance)

Alpha convention. Chen & Yuan's prose sets alpha = 0 (exact arbitrage pricing),
but the model supports a small per-asset alpha for exploration. ALPHA_RANGE below
is a small default band in percent/month; pass alpha_range=(0.0, 0.0) for the
exact alpha = 0 case.

Units: everything is in *percent* per month, inherited from the French
calibration (see factor_data.py and REPLICATION.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from subspace_mv.factor_data import FactorCalibration

# Factor-loading ranges from Section 3.1 prose: market, size (SMB), value (HML).
LOADING_RANGES = {
    "Mkt-RF": (0.9, 1.2),
    "SMB": (-0.3, 1.4),
    "HML": (-0.5, 0.9),
}

# Idiosyncratic *variance* range (percent^2); see REPLICATION.md for units rationale.
IDIO_VAR_RANGE = (0.10, 0.30)

# Small per-asset Jensen's alpha band (percent/month). Deliberately small for
# inspection; not tuned to any target. Pass (0.0, 0.0) for the alpha = 0 case.
ALPHA_RANGE = (-0.01, 0.01)


@dataclass
class SimConfig:
    """Fixed per-market draw of loadings, idiosyncratic variances, and alphas.

    These are the asset-specific parameters that stay fixed across the Monte
    Carlo repetitions (only the return samples r_t are redrawn each run).
    """

    B: np.ndarray  # (N, 3) factor loadings
    idio_var: np.ndarray  # (N,) diagonal of Sigma_eps
    alpha: np.ndarray  # (N,) per-asset Jensen's alpha (percent/month); zeros if disabled
    calib: FactorCalibration

    @property
    def n_assets(self) -> int:
        return self.B.shape[0]


def sample_factor_loadings(n_assets: int, rng: np.random.Generator) -> np.ndarray:
    """Draw B: each column uniform on its Section 3.1 range, independent across assets."""
    cols = [
        rng.uniform(lo, hi, size=n_assets)
        for (lo, hi) in (LOADING_RANGES[name] for name in ("Mkt-RF", "SMB", "HML"))
    ]
    return np.column_stack(cols)  # (N, 3)


def sample_idiosyncratic_variances(
    n_assets: int, rng: np.random.Generator, var_range: tuple[float, float] = IDIO_VAR_RANGE
) -> np.ndarray:
    """Draw diagonal idiosyncratic variances ~ Uniform(var_range)."""
    lo, hi = var_range
    return rng.uniform(lo, hi, size=n_assets)


def sample_alphas(
    n_assets: int, rng: np.random.Generator, alpha_range: tuple[float, float] = ALPHA_RANGE
) -> np.ndarray:
    """Draw per-asset Jensen's alpha ~ Uniform(alpha_range), in percent/month.

    Pass alpha_range=(0.0, 0.0) for the exact-arbitrage-pricing (alpha = 0) case.
    """
    lo, hi = alpha_range
    if lo == 0.0 and hi == 0.0:
        return np.zeros(n_assets)
    return rng.uniform(lo, hi, size=n_assets)


def make_sim_config(
    n_assets: int,
    calib: FactorCalibration,
    rng: np.random.Generator,
    alpha_range: tuple[float, float] = ALPHA_RANGE,
) -> SimConfig:
    """Draw the fixed per-market loadings, idiosyncratic variances, and alphas.

    alpha_range defaults to the small ALPHA_RANGE band (percent/month); pass
    (0.0, 0.0) for the alpha = 0 case.
    """
    B = sample_factor_loadings(n_assets, rng)
    idio_var = sample_idiosyncratic_variances(n_assets, rng)
    alpha = sample_alphas(n_assets, rng, alpha_range=alpha_range)
    return SimConfig(B=B, idio_var=idio_var, alpha=alpha, calib=calib)


def population_moments(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, Sigma): true population mean and covariance of asset returns.

    mu    = alpha + B mu_f   (Eq. 9);   Sigma = B Sigma_f B^T + diag(idio_var) (Eq. 8).
    Alpha enters only the mean, never the covariance.
    """
    mu = cfg.alpha + cfg.B @ cfg.calib.mean
    Sigma = cfg.B @ cfg.calib.cov @ cfg.B.T + np.diag(cfg.idio_var)
    Sigma = 0.5 * (Sigma + Sigma.T)  # enforce exact symmetry
    return mu, Sigma


def simulate_returns(cfg: SimConfig, n_months: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate a (T, N) panel of monthly excess returns from the factor model.

    f_t ~ N(mu_f, Sigma_f); eps_t ~ N(0, diag(idio_var)); r_t = alpha + B f_t + eps_t.
    """
    factors = rng.multivariate_normal(cfg.calib.mean, cfg.calib.cov, size=n_months)  # (T, 3)
    noise = rng.normal(size=(n_months, cfg.n_assets)) * np.sqrt(cfg.idio_var)  # (T, N)
    returns = cfg.alpha + factors @ cfg.B.T + noise  # (T, N), alpha broadcast over months
    return returns
