#!/usr/bin/env python3
"""Train and validate one decision-augmented node-wise voltage surrogate.

All selected nodes come from training only. Holdout decisions and stochastic
design are pre-specified; no holdout data enter model fitting.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, HIGH_V, LOW_V
from pce_powerflow.mixed_pce import fit_mixed_pce, mixed_matrix
from pce_powerflow.structured_voltage import select_critical_nodes, overvoltage_metrics
from pce_powerflow.planning_surrogate import augment, planning_terms, SOURCE_RANGE, PV_SCALE_RANGE
from run_lhs_reference import load_baseline_csv
from audit_structured_ridge import svd_ridge_loo

TRAIN_SEED=85120
DECISION_SEED=85121
TEST_SEED=85122
# Prespecified validation settings: include likely boundaries and domain edges.
SETTINGS=((1.0,1.5),(1.0,1.75),(1.0,1.8),
          (1.0125,1.25),(1.0125,1.4),(1.0125,1.5),
          (1.025,.9),(1.025,1.0),(1.025,1.1),
          (1.0375,0.),(1.0375,.3),(1.0375,.6),
          (1.05,0.),(1.05,1.0))


def voltage(feeder,z,source,pv_scale):
    dss=feeder.dss
    dss.Vsources.Name("source")
    dss.Vsources.PU(float(source))
    p,q,pv=feeder.scenario.physical(z)
    y=feeder.solve(p,q,pv*pv_scale)
    v=np.asarray(dss.Circuit.AllBusVMag(),dtype=float)[feeder.lv]
    if not np.isfinite(v).all() or not np.isclose(v.max(),y[2],rtol=0,atol=1e-9):
        raise RuntimeError("Invalid LV voltage output")
    return v


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training",type=int,default=1600)
    parser.add_argument("--samples",type=int,default=2000)
    args=parser.parse_args()
    if args.training<10 or args.samples<2:
        raise ValueError("Use >=10 training and >=2 reference scenarios per setting")
    data=ROOT/"data/European_LV_Test_Feeder"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means)
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=1.025)
    lv_names=np.asarray(feeder.nodes)[feeder.lv]
    families=scenario.families+("uniform","uniform")
    linear_scale=np.array([1. if f=="normal" else np.sqrt(3) for f in families])
    z=scenario.sample(args.training,seed=TRAIN_SEED)
    dec=qmc.LatinHypercube(d=2,seed=DECISION_SEED).random(args.training)
    sources=SOURCE_RANGE[0]+np.ptp(SOURCE_RANGE)*dec[:,0]
    pv_scales=PV_SCALE_RANGE[0]+np.ptp(PV_SCALE_RANGE)*dec[:,1]
    x=augment(z,sources,pv_scales)
    print(f"Decision-augmented surrogate: {scenario.dimension} stochastic + 2 planning inputs",flush=True)
    print(f"Training: {args.training} solves across source {SOURCE_RANGE} and PV scale {PV_SCALE_RANGE}",flush=True)
    start=time.perf_counter()
    v=np.array([voltage(feeder,zi,s,p) for zi,s,p in zip(z,sources,pv_scales)])
    train_s=time.perf_counter()-start
    selected=select_critical_nodes(v)
    nodes=lv_names[selected]
    print(f"Training solves: {train_s:.3f}s | {len(nodes)} selected nodes: {', '.join(nodes)}",flush=True)
    targets=v[:,selected]
    del v
    quad=planning_terms(scenario,2)
    index={term:i for i,term in enumerate(quad)}
    coeffs={}
    intercepts={}
    fit_times={}
    for kind in ("ridge","PCE"):
        start=time.perf_counter()
        c=np.zeros((len(quad),len(nodes)))
        b=np.zeros(len(nodes))
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for j,node in enumerate(nodes):
                if kind=="ridge":
                    _,alpha,coef,b[j]=svd_ridge_loo(x*linear_scale,targets[:,j])
                    for i,value in enumerate(coef):
                        c[index[((i,1),)],j]=value
                    print(f"  Ridge {node}: alpha={alpha:g}",flush=True)
                else:
                    model=fit_mixed_pce(x,targets[:,j],scenario,
                                        basis_builder=planning_terms,families=families)
                    if model is None:
                        raise RuntimeError("No PCE model selected")
                    b[j]=model.intercept
                    for term,coef in zip(model.terms,model.coefficients):
                        c[index[term],j]=coef
                    print(f"  PCE {node}: degree={model.degree} terms={len(model.terms)}",flush=True)
        if not np.isfinite(c).all() or not np.isfinite(b).all():
            raise RuntimeError(f"Nonfinite {kind} model")
        fit_times[kind]=time.perf_counter()-start
        coeffs[kind],intercepts[kind]=c,b
        print(f"{kind}: fit {fit_times[kind]:.3f}s; warnings={len(caught)}",flush=True)
        if caught:
            print(f"  First warning: {caught[0].category.__name__}: {caught[0].message}",flush=True)
    # Independent stochastic draws are reused across fixed decisions.
    zr=scenario.sample(args.samples,seed=TEST_SEED)
    rows=[]
    arrays=dict(z=zr,settings=np.asarray(SETTINGS),nodes=nodes,source_range=SOURCE_RANGE,
                pv_scale_range=PV_SCALE_RANGE,pv_reference_kw=scenario.pv_reference_kw,
                pv_indices=scenario.pv_indices,train_seed=TRAIN_SEED,decision_seed=DECISION_SEED,
                test_seed=TEST_SEED,train_s=train_s,training_x=x,training_targets=targets)
    for kind in coeffs:
        arrays[f"{kind}_coefficients"]=coeffs[kind]
        arrays[f"{kind}_intercepts"]=intercepts[kind]
    # Store canonical polynomial coordinates so the coefficients are self-describing.
    terms_array=np.full((len(quad),2,2),-1,dtype=int)
    for i,term in enumerate(quad):
        terms_array[i,:len(term),:]=term
    arrays["basis_terms"]=terms_array
    arrays["families"]=np.array(families)
    print("\nIndependent fixed-decision validation (overvoltage only)")
    print("Source  Scale  Ref risk% Ridge risk% PCE risk% Ridge RMSE(mV) PCE RMSE(mV) Omitted violations")
    for k,(source,pv_scale) in enumerate(SETTINGS):
        start=time.perf_counter()
        truth=np.empty(args.samples)
        vmin=np.empty(args.samples)
        oracle=np.empty(args.samples)
        for i,zi in enumerate(zr):
            vi=voltage(feeder,zi,source,pv_scale)
            truth[i],vmin[i],oracle[i]=vi.max(),vi.min(),vi[selected].max()
        ref_s=time.perf_counter()-start
        xx=augment(zr,source,pv_scale)
        results={}
        arrays[f"truth_{k}"],arrays[f"vmin_{k}"],arrays[f"oracle_{k}"]=truth,vmin,oracle
        omitted=int(np.sum((truth>HIGH_V)&(oracle<=HIGH_V)))
        for kind in coeffs:
            # Drop zero columns jointly across output nodes before propagation.
            active=np.flatnonzero(np.any(coeffs[kind]!=0,axis=1))
            start=time.perf_counter()
            with threadpool_limits(limits=1):
                phi=mixed_matrix(xx,[quad[i] for i in active],families)
                pred=(phi@coeffs[kind][active]+intercepts[kind]).max(axis=1)
            pred_s=time.perf_counter()-start
            m=overvoltage_metrics(truth,pred,HIGH_V)
            results[kind]=m
            arrays[f"{kind}_{k}"]=pred
            rows.append(dict(source_pu=source,pv_scale=pv_scale,
                scheduled_pv_kw=pv_scale*scenario.pv_reference_kw.sum(),model=kind,
                n_train=args.training,n_test=args.samples,n_nodes=len(nodes),
                oracle_missed=omitted,oracle_max_gap_v=float(np.max(truth-oracle)),
                reference_undervoltage_pct=float(100*np.mean(vmin<LOW_V)),
                train_s=train_s,fit_s=fit_times[kind],reference_s=ref_s,predict_s=pred_s,**m))
        a,b=results["ridge"],results["PCE"]
        print(f"{source:6.4f} {pv_scale:6.2f} {a['reference_risk_pct']:9.3f} "
              f"{a['predicted_risk_pct']:11.3f} {b['predicted_risk_pct']:9.3f} "
              f"{1000*a['rmse_v']:14.3f} {1000*b['rmse_v']:12.3f} {omitted:18d}",flush=True)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    stem=f"der_planning_n{args.training}_test{args.samples}_seed{TEST_SEED}"
    with (out/f"{stem}_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/f"{stem}_models_predictions.npz",**arrays)
    print(f"Saved {stem}_metrics.csv and _models_predictions.npz")
    print("No optimization or capacity certification yet; inspect validation first.")


if __name__=="__main__":
    main()
