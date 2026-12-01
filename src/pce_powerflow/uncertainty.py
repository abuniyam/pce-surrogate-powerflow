"""Uncertainty-model helpers for the probabilistic power-flow study."""

from __future__ import annotations

import numpy as np


def gaussian_load_samples(
    means_kw,
    n_samples: int,
    *,
    std_kw: float = 0.1,
    seed: int = 42,
    minimum_kw: float | None = None,
) -> np.ndarray:
    """Sample independent Gaussian active-power demands.

    The published base scenario models each of the 55 active-power demands as
    an independent Gaussian variable N(P_Li, 0.1^2), where P_Li is that load's
    original 09:26 demand. By default this reproduces the untruncated Gaussian
    assumption; minimum_kw can be supplied for a later physical sensitivity
    study.
    """
    means = np.asarray(means_kw, dtype=float)
    if means.ndim != 1 or means.size == 0:
        raise ValueError("means_kw must be a non-empty 1D sequence")
    if np.any(means < 0):
        raise ValueError("mean load values must be non-negative")
    if std_kw < 0:
        raise ValueError("std_kw must be non-negative")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)
    samples = rng.normal(
        loc=means,
        scale=float(std_kw),
        size=(n_samples, means.size),
    )
    if minimum_kw is not None:
        samples = np.maximum(samples, float(minimum_kw))
    return samples
