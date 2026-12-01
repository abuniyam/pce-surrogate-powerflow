"""Uncertainty-model helpers.

The precise distributions used in the final benchmark will be documented and
validated before the PCE experiment is frozen. This module already provides a
reproducible independent-Gaussian sampler for development and testing.
"""

from __future__ import annotations

import numpy as np


def gaussian_load_samples(
    means_kw,
    coefficient_of_variation: float,
    n_samples: int,
    *,
    seed: int = 42,
    minimum_kw: float = 0.0,
) -> np.ndarray:
    """Sample independent Gaussian active-power demands.

    Parameters
    ----------
    means_kw:
        One mean active-power value per load.
    coefficient_of_variation:
        Standard deviation divided by mean.
    n_samples:
        Number of stochastic realizations.
    seed:
        Random seed for reproducibility.
    minimum_kw:
        Lower clipping bound. A non-negative bound prevents nonphysical demand.
    """
    means = np.asarray(means_kw, dtype=float)
    if means.ndim != 1 or means.size == 0:
        raise ValueError("means_kw must be a non-empty 1D sequence")
    if np.any(means < 0):
        raise ValueError("mean load values must be non-negative")
    if coefficient_of_variation < 0:
        raise ValueError("coefficient_of_variation must be non-negative")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)
    sigma = coefficient_of_variation * means
    samples = rng.normal(loc=means, scale=sigma, size=(n_samples, means.size))
    return np.maximum(samples, minimum_kw)
