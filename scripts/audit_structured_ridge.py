#!/usr/bin/env python3
"""Investigate ridge fitting warnings and cross-check predictions with SVD-LOOCV.

Recreates only the training simulations; reuses the saved independent reference.
No PCE training, no changes to any benchmark files.
"""
from __future__ import annotations

import sys
import warnings
import platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import svd
import sklearn
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits, threadpool_info

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, HIGH_V
from pce_powerflow.structured_voltage import select_critical_nodes
from run_lhs_reference import load_baseline_csv
from run_der_structured_voltage import ALPHAS, lv_voltages


def svd_ridge_loo(x,y):
    """Independent closed-form LOOCV for ridge with an unpenalized intercept."""
    xm=x.mean(axis=0)
    ym=y.mean()
    u,s,vt=svd(x-xm,full_matrices=False)
    uy=u.T@(y-ym)
    best=None
    for alpha in ALPHAS:
        shrink=s*s/(s*s+alpha)
        fitted=ym+u@(shrink*uy)
        leverage=1/len(y)+(u*u)@shrink
        residual=(y-fitted)/(1-leverage)
        score=float(np.mean(residual**2))
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite independent LOOCV score")
        if best is None or score<best[0]:
            coef=vt.T@((s/(s*s+alpha))*uy)
            best=(score,alpha,coef,float(ym-xm@coef))
    return best


def main():
    print(f"Python {platform.python_version()} | {platform.machine()} | {platform.platform()}")
    print(f"NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print("Numerical libraries:",threadpool_info())
    data=ROOT/"data/European_LV_Test_Feeder"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means)
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=1.025)
    scale=np.array([1.0 if f=="normal" else np.sqrt(3) for f in scenario.families])
    path=ROOT/"results/der_30pv_source1.025_structured_10000_seed73021_n250-800_predictions.npz"
    with np.load(path,allow_pickle=False) as archive, threadpool_limits(limits=1):
        zr=archive["z"]*scale
        truth=archive["reference_vmax"]
        for n in (250,800):
            z=scenario.sample(n,seed=1000+n)
            v=np.array([lv_voltages(feeder,zi) for zi in z])
            chosen=select_critical_nodes(v)
            nodes=np.asarray(feeder.nodes)[feeder.lv][chosen]
            if not np.array_equal(nodes,archive[f"nodes_{n}"]):
                raise RuntimeError("Recreated node selection differs from original")
            x=z*scale
            for structure,targets in (("Direct",v.max(axis=1)[:,None]),("Node-wise",v[:,chosen])):
                original,alternative=[],[]
                for j,y in enumerate(targets.T):
                    label="Vmax" if structure=="Direct" else str(nodes[j])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model=RidgeCV(alphas=ALPHAS).fit(x,y)
                        # Prediction warnings are captured separately from the original fitting warnings.
                    for w in caught:
                        print(f"RIDGE FIT WARNING {w.category.__name__}: {w.message} | {w.filename}:{w.lineno}")
                    with warnings.catch_warnings(record=True) as other:
                        warnings.simplefilter("always")
                        score,alpha,coef,intercept=svd_ridge_loo(x,y)
                        pred=model.predict(zr)
                        alt=zr@coef+intercept
                    for w in other:
                        print(f"AUDIT WARNING {w.category.__name__}: {w.message} | {w.filename}:{w.lineno}")
                    if not np.isfinite(pred).all() or not np.isfinite(alt).all():
                        raise RuntimeError("Nonfinite predictions in ridge audit")
                    original.append(pred)
                    alternative.append(alt)
                    print(f"N={n} {structure} {label}: RidgeCV alpha={model.alpha_:.3g}, "
                          f"SVD alpha={alpha:.3g}, warnings={len(caught)}, "
                          f"max prediction difference={np.max(np.abs(pred-alt)):.8g} V")
                a=np.column_stack(original).max(axis=1)
                b=np.column_stack(alternative).max(axis=1)
                saved=archive[f"{structure}_ridge_{n}"]
                print(f"  MAXIMUM: recreated vs saved max difference={np.max(np.abs(a-saved)):.8g} V; "
                      f"SVD vs saved={np.max(np.abs(b-saved)):.8g} V; "
                      f"SVD risk={100*np.mean(b>HIGH_V):.3f}% "
                      f"RMSE={1000*np.sqrt(np.mean((truth-b)**2)):.3f} mV",flush=True)
    print("Audit complete. Original files unchanged.")


if __name__=="__main__":
    main()
