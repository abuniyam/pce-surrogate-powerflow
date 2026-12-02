#!/usr/bin/env python3
"""Screen the conditional hosting frontier and independently verify candidates.

Reuse trained PCE/ridge coefficients; no surrogate retraining. The optimization
is a finite grid search, not a continuous global optimum or risk certificate.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import eval_legendre
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, HIGH_V, LOW_V
from pce_powerflow.mixed_pce import mixed_matrix
from pce_powerflow.planning_surrogate import SOURCE_RANGE, PV_SCALE_RANGE, planning_terms
from run_lhs_reference import load_baseline_csv
from run_der_planning_surrogate import voltage

SEARCH_SEED=85123
VERIFY_SEED=85124
SOURCES=(1.,1.005,1.0125,1.02,1.025,1.03,1.0375,1.04,1.045,1.05)


def decision_blocks(z,terms,families,coef,intercept):
    """Factor the polynomial into stochastic blocks and decision polynomials."""
    d=z.shape[1]
    groups={}
    for i,term in enumerate(terms):
        if not np.any(coef[i]):
            continue
        key=tuple((j-d,k) for j,k in term if j>=d)
        stochastic=tuple((j,k) for j,k in term if j<d)
        groups.setdefault(key,[]).append((i,stochastic))
    blocks={}
    for key,items in groups.items():
        indices,subterms=zip(*items)
        blocks[key]=mixed_matrix(z,list(subterms),families[:d])@coef[list(indices)]
    blocks[()]=blocks.get((),np.zeros((len(z),len(intercept))))+intercept
    return blocks


def maximum(blocks,source,scale):
    if not SOURCE_RANGE[0]<=source<=SOURCE_RANGE[1] or not PV_SCALE_RANGE[0]<=scale<=PV_SCALE_RANGE[1]:
        raise ValueError("Decision outside fitted domain")
    x=(2*(source-SOURCE_RANGE[0])/(SOURCE_RANGE[1]-SOURCE_RANGE[0])-1,
       2*(scale-PV_SCALE_RANGE[0])/(PV_SCALE_RANGE[1]-PV_SCALE_RANGE[0])-1)
    v=blocks[()].copy()
    for key,block in blocks.items():
        if key:
            factor=np.prod([np.sqrt(2*k+1)*eval_legendre(k,x[j]) for j,k in key])
            v+=factor*block
    return v.max(axis=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-samples",type=int,default=10000)
    parser.add_argument("--verify-samples",type=int,default=10000)
    args=parser.parse_args()
    if min(args.search_samples,args.verify_samples)<2:
        raise ValueError("Use at least two samples per design")
    out=ROOT/"results"
    path=out/"der_planning_n1600_test2000_seed85122_models_predictions.npz"
    data=ROOT/"data/European_LV_Test_Feeder"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means)
    terms=planning_terms(scenario,2)
    with np.load(path,allow_pickle=False) as archive:
        saved_terms=[tuple((int(i),int(k)) for i,k in t if i>=0) for t in archive["basis_terms"]]
        families=tuple(archive["families"])
        if (saved_terms!=terms or families!=scenario.families+("uniform","uniform")
            or not np.array_equal(archive["pv_indices"],scenario.pv_indices)
            or not np.array_equal(archive["pv_reference_kw"],scenario.pv_reference_kw)
            or not np.array_equal(archive["source_range"],SOURCE_RANGE)
            or not np.array_equal(archive["pv_scale_range"],PV_SCALE_RANGE)):
            raise ValueError("Saved model metadata differs from scenario")
        nodes=archive["nodes"]
        params={m:(archive[f"{m}_coefficients"],archive[f"{m}_intercepts"]) for m in ("ridge","PCE")}
        z0=archive["z"]
        for m,(c,b) in params.items():
            if c.shape!=(len(terms),len(nodes)) or b.shape!=(len(nodes),) or not np.isfinite(c).all() or not np.isfinite(b).all():
                raise ValueError("Invalid saved model coefficients")
            with threadpool_limits(limits=1):
                blocks=decision_blocks(z0,terms,families,c,b)
                for k,(u,s) in enumerate(archive["settings"]):
                    if not np.allclose(maximum(blocks,u,s),archive[f"{m}_{k}"],rtol=0,atol=1e-8):
                        raise RuntimeError("Archived prediction replay failed")
    print("Both saved surrogates reproduced at all 14 validation settings.",flush=True)
    z=scenario.sample(args.search_samples,seed=SEARCH_SEED)
    kw=float(scenario.pv_reference_kw.sum())
    # Scan whole domain at 0.01 scale resolution; no monotonicity assumption.
    scales=np.linspace(0,1.8,181)
    rows=[]
    start=time.perf_counter()
    print("Source  Model  Target%  Scale    Scheduled kW  Estimated risk%",flush=True)
    with threadpool_limits(limits=1):
        for m,(c,b) in params.items():
            blocks=decision_blocks(z,terms,families,c,b)
            for u in SOURCES:
                risks=np.array([100*np.mean(maximum(blocks,u,s)>HIGH_V) for s in scales])
                for limit in (5.,4.):
                    feasible=np.flatnonzero(risks<=limit)
                    j=int(feasible[-1]) if len(feasible) else None
                    row=dict(source_pu=u,model=m,target_risk_pct=limit,
                             pv_scale=float(scales[j]) if j is not None else "",
                             scheduled_pv_kw=float(kw*scales[j]) if j is not None else "",
                             estimated_risk_pct=float(risks[j]) if j is not None else "")
                    rows.append(row)
                    if j is not None:
                        print(f"{u:6.4f} {m:6s} {limit:7.1f} {scales[j]:6.2f} {kw*scales[j]:13.3f} {risks[j]:15.3f}",flush=True)
                    else:
                        print(f"{u:6.4f} {m:6s} {limit:7.1f}  no feasible tested setting",flush=True)
    print(f"Surrogate search: {time.perf_counter()-start:.3f}s (includes polynomial block construction).")
    # Verify both PCE and ridge choices at representative fixed source settings.
    # Deduplicate identical decisions and freeze all choices before verification.
    choices={}
    for r in rows:
        if r["source_pu"] in (1.,1.025,1.0375) and r["pv_scale"]!="":
            key=(r["source_pu"],r["pv_scale"])
            choices.setdefault(key,[]).append(f"{r['model']}@{r['target_risk_pct']:g}%")
    zr=scenario.sample(args.verify_samples,seed=VERIFY_SEED)
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=1.025)
    results=[]
    print("\nIndependent OpenDSS verification (no model adjustment from these results)",flush=True)
    print("Source  Scale    PV kW  P(over)% P(under)%  P(any)%  Vmax P95   Decision",flush=True)
    for (u,s),labels in sorted(choices.items()):
        start=time.perf_counter()
        bounds=np.empty((args.verify_samples,2))
        for i,zi in enumerate(zr):
            v=voltage(feeder,zi,u,s)
            bounds[i]=v.min(),v.max()
        over=bounds[:,1]>HIGH_V
        under=bounds[:,0]<LOW_V
        risk=float(100*np.mean(over|under))
        row=dict(source_pu=u,pv_scale=s,scheduled_pv_kw=kw*s,
                 chosen_by="; ".join(labels),n_verify=args.verify_samples,verify_seed=VERIFY_SEED,
                 over_pct=float(100*over.mean()),under_pct=float(100*under.mean()),
                 joint_pct=risk,vmax_p95_v=float(np.quantile(bounds[:,1],.95)),
                 empirical_feasible=bool(risk<=5),reference_s=time.perf_counter()-start)
        results.append(row)
        print(f"{u:6.4f} {s:6.2f} {kw*s:8.3f} {row['over_pct']:9.3f} {row['under_pct']:9.3f} "
              f"{risk:8.3f} {row['vmax_p95_v']:9.4f} {'PASS' if risk<=5 else 'FAIL'}",flush=True)
    stem=f"der_planning_frontier_search{args.search_samples}_verify{args.verify_samples}"
    for suffix,records in (("screen",rows),("verification",results)):
        if not records:
            continue
        with (out/f"{stem}_{suffix}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("Saved frontier screen and verification CSVs; previous outputs unchanged.")
    print("4% is a heuristic screening margin, not a statistical guarantee. PASS denotes only the empirical snapshot voltage screen.")


if __name__=="__main__":
    main()
