"""Sparse orthonormal Hermite polynomial chaos for independent normal inputs."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import factorial

import numpy as np
from scipy.special import eval_hermitenorm
from sklearn.linear_model import LassoLarsCV
from sklearn.model_selection import KFold


def hyperbolic_basis(dimension: int, degree: int, q: float = 0.8):
    """Nonconstant multi-indices satisfying sum(alpha**q) <= degree**q.

    Generate sparse supports directly instead of enumerating (degree+1)**d.
    """
    if dimension < 1 or degree < 1 or not 0 < q <= 1:
        raise ValueError("Invalid basis configuration")
    terms = []
    for support_size in range(1, min(dimension, int(degree**q + 1e-10)) + 1):
        powers = [
            p for p in product(range(1, degree + 1), repeat=support_size)
            if sum(x**q for x in p) <= degree**q + 1e-10
        ]
        for support in combinations(range(dimension), support_size):
            for p in powers:
                terms.append(tuple(zip(support, p)))
    return terms


def design_matrix(z, terms):
    """Evaluate products of probabilists' Hermite polynomials / sqrt(n!)."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("z must be samples x dimensions")
    out = np.ones((len(z), len(terms)))
    cache = {}
    for j, term in enumerate(terms):
        for i, power in term:
            key = (i, power)
            if key not in cache:
                cache[key] = eval_hermitenorm(power, z[:, i]) / np.sqrt(factorial(power))
            out[:, j] *= cache[key]
    return out


@dataclass
class SparsePCE:
    terms: list
    coefficients: np.ndarray
    intercept: float
    degree: int
    cv_mse: float
    candidates: int

    def predict(self, z):
        return self.intercept + design_matrix(z, self.terms) @ self.coefficients

    @property
    def mean(self):
        return self.intercept

    @property
    def std(self):
        return float(np.linalg.norm(self.coefficients))


def fit_sparse_pce(z, y, degrees=(1, 2, 3), q=0.8, seed=17):
    """Choose the degree and L1 penalty using training-only five-fold CV.

    This is a practical Lasso-LARS PCE variant, not an exact reimplementation
    of the original paper's degree 1-6 BASPC/leave-one-out algorithm.
    """
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    best = None
    for degree in degrees:
        terms = hyperbolic_basis(z.shape[1], degree, q)
        phi = design_matrix(z, terms)
        reg = LassoLarsCV(cv=cv, max_iter=min(100, len(y) - 2), n_jobs=1).fit(phi, y)
        # cv_mse_path_ is evaluated over a common alpha grid across folds.
        score = float(np.min(np.mean(reg.mse_path_, axis=1)))
        keep = np.flatnonzero(reg.coef_ != 0)
        candidate = SparsePCE([terms[i] for i in keep], reg.coef_[keep].copy(),
                              float(reg.intercept_), degree, score, len(terms))
        if best is None or candidate.cv_mse < best.cv_mse:
            best = candidate
    return best
