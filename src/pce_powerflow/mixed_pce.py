"""Mixed Hermite-Legendre PCE with an interpretable quadratic candidate set."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from math import factorial
import numpy as np
from scipy.special import eval_hermitenorm, eval_legendre
from sklearn.linear_model import LassoLarsCV
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .der_scenario import N_LOADS


def terms_for(scenario, degree):
    d = scenario.dimension
    terms = [((i,1),) for i in range(d)]
    if degree == 1:
        return terms
    if degree != 2:
        raise ValueError("Only degrees 1 and 2 supported")
    terms += [((i,2),) for i in range(d)]
    # Physically motivated interactions: load/PF, co-located PV/load
    # and PV/PF, plus all PV-PV pairs for joint export and losses.
    terms += [((i,1),(N_LOADS+i,1)) for i in range(N_LOADS)]
    for j,i in enumerate(scenario.pv_indices):
        k=2*N_LOADS+j
        terms += [((int(i),1),(k,1)), ((N_LOADS+int(i),1),(k,1))]
    terms += [((i,1),(j,1)) for i,j in combinations(range(2*N_LOADS,d),2)]
    return terms


def mixed_matrix(z, terms, families):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != len(families):
        raise ValueError("Invalid mixed design matrix input")
    out = np.ones((len(z),len(terms)))
    cache = {}
    for j,term in enumerate(terms):
        for i,k in term:
            if (i,k) not in cache:
                if families[i] == "normal":
                    cache[i,k] = eval_hermitenorm(k,z[:,i])/np.sqrt(factorial(k))
                elif families[i] == "uniform":
                    cache[i,k] = np.sqrt(2*k+1)*eval_legendre(k,z[:,i])
                else:
                    raise ValueError("Unknown input family")
            out[:,j] *= cache[i,k]
    return out


@dataclass
class MixedPCE:
    terms: list
    coefficients: np.ndarray
    intercept: float
    families: tuple
    degree: int

    def predict(self,z):
        return self.intercept + mixed_matrix(z,self.terms,self.families)@self.coefficients

    @property
    def std(self):
        return float(np.linalg.norm(self.coefficients))


def fit_mixed_pce(z,y,scenario,*,basis_builder=terms_for,families=None):
    families = scenario.families if families is None else tuple(families)
    best, best_score = None, float("inf")
    cv=KFold(n_splits=5,shuffle=True,random_state=17)
    with threadpool_limits(limits=1):
        for degree in (1,2):
            terms=basis_builder(scenario,degree)
            phi=mixed_matrix(z,terms,families)
            reg=LassoLarsCV(cv=cv,max_iter=min(500,len(y)-2),n_jobs=1).fit(phi,y)
            score=float(np.min(np.mean(reg.mse_path_,axis=1)))
            keep=np.flatnonzero(reg.coef_ != 0)
            if score < best_score:
                best_score=score
                best=MixedPCE([terms[i] for i in keep],reg.coef_[keep].copy(),
                              float(reg.intercept_),families,degree)
    return best
