"""Three-factor return model and population moments (Chen & Yuan 2016, Section 3.1).

Return model (Eq. 8, with alpha = 0 as dictated by exact arbitrage pricing):

    r_t = B f_t + eps_t,

where f_t ~ N(mu_f, Sigma_f) are the three calibrated factors, B holds the
per-asset loadings, and eps_t ~ N(0, Sigma_eps) is diagonal idiosyncratic noise.

Population moments implied by the model:

    mu    = B mu_f                    (since E[eps] = 0, alpha = 0)
    Sigma = B Sigma_f B^T + Sigma_eps (Eq. 8 covariance structure)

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


@dataclass
class SimConfig:
    """Fixed per-market draw of loadings and idiosyncratic variances.

    These are the asset-specific parameters that stay fixed across the Monte
    Carlo repetitions (only the return samples r_t are redrawn each run).
    """

    B: np.ndarray  # (N, 3) factor loadings
    idio_var: np.ndarray  # (N,) diagonal of Sigma_eps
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


def make_sim_config(
    n_assets: int, calib: FactorCalibration, rng: np.random.Generator
) -> SimConfig:
    """Draw the fixed per-market loadings and idiosyncratic variances."""
    B = sample_factor_loadings(n_assets, rng)
    idio_var = sample_idiosyncratic_variances(n_assets, rng)
    return SimConfig(B=B, idio_var=idio_var, calib=calib)


def population_moments(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, Sigma): true population mean and covariance of asset returns.

    mu    = B mu_f;   Sigma = B Sigma_f B^T + diag(idio_var).
    """
    mu = cfg.B @ cfg.calib.mean
    Sigma = cfg.B @ cfg.calib.cov @ cfg.B.T + np.diag(cfg.idio_var)
    Sigma = 0.5 * (Sigma + Sigma.T)  # enforce exact symmetry
    return mu, Sigma


def simulate_returns(cfg: SimConfig, n_months: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate a (T, N) panel of monthly excess returns from the factor model.

    f_t ~ N(mu_f, Sigma_f); eps_t ~ N(0, diag(idio_var)); r_t = B f_t + eps_t.
    """
    factors = rng.multivariate_normal(cfg.calib.mean, cfg.calib.cov, size=n_months)  # (T, 3)
    noise = rng.normal(size=(n_months, cfg.n_assets)) * np.sqrt(cfg.idio_var)  # (T, N)
    returns = factors @ cfg.B.T + noise  # (T, N)
    return returns
