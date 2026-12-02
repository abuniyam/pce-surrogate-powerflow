#!/usr/bin/env python3
"""Train sparse PCE and linear surrogates and compare against held-out OpenDSS."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.pce import fit_sparse_pce
from pce_powerflow.power_flow import compile_snapshot, set_load_kw, voltage_at_node_v
from run_lhs_reference import load_baseline_csv, lhs_gaussian_samples


def evaluate(master, names, samples, node="899.1"):
    dss = compile_snapshot(master)
    y = np.empty(len(samples))
    start = time.perf_counter()
    for i, sample in enumerate(samples):
        set_load_kw(dss, names, sample, power_factor=0.95)
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(f"Nonconvergent power flow at sample {i}")
        y[i] = voltage_at_node_v(dss, node)
    return y, time.perf_counter() - start


def probabilities(y):
    return [100*np.mean(y <= 250.0),
            100*np.mean((y > 250.4) & (y <= 250.8)),
            100*np.mean(y > 250.8)]


def metrics(y, pred, reference, simulated):
    rmse = float(np.sqrt(np.mean((y-pred)**2)))
    return dict(rmse_v=rmse, nrmse=rmse/np.std(y, ddof=1),
                r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),
                max_abs_error_v=float(np.max(np.abs(y-pred))),
                mean_v=float(simulated.mean()), std_v=float(simulated.std(ddof=1)),
                ks=float(ks_2samp(reference, simulated).statistic),
                wasserstein_v=float(wasserstein_distance(reference, simulated)),
                p_le_250_pct=probabilities(simulated)[0],
                p_2504_2508_pct=probabilities(simulated)[1],
                p_gt_2508_pct=probabilities(simulated)[2])


def make_figures(reference, predictions, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(min(reference.min(), *(p.min() for p in predictions.values())),
                       max(reference.max(), *(p.max() for p in predictions.values())), 80)
    ax.hist(reference, bins=bins, density=True, histtype="stepfilled",
            alpha=.18, color="gray", label="100k LHS / OpenDSS")
    for n in (50,250,800):
        ax.hist(predictions[f"PCE_{n}"], bins=bins, density=True,
                histtype="step", linewidth=1.5, label=f"PCE / {n}")
    ax.set(xlabel="Bus 899 phase-A voltage (V)", ylabel="Probability density (1/V)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"pce_density.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4.5))
    for model in ("Linear ridge", "Sparse PCE"):
        subset = [r for r in rows if r["model"] == model]
        ax.loglog([r["n_train"] for r in subset], [max(r["rmse_v"],1e-15) for r in subset],
                  marker="o", label=model)
    ax.set(xlabel="Training power-flow evaluations", ylabel="Independent validation RMSE (V)")
    ax.grid(True, which="both", alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"pce_validation.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=int, default=1000)
    args = parser.parse_args()
    if args.validation < 10:
        raise ValueError("Use at least 10 validation points")
    data = ROOT / "data/European_LV_Test_Feeder"
    out = ROOT / "results"
    master = data / "Master_snapshot.dss"
    names, means = load_baseline_csv(data/"baseline_loads_0926.csv")
    reference = np.loadtxt(out/"lhs_reference_peak_100000.csv", delimiter=",", skiprows=1, usecols=1)
    if reference.shape != (100000,) or not np.isfinite(reference).all():
        raise ValueError("Expected the completed 100,000-sample reference CSV")
    # Independent designs for training and held-out error; identical designs
    # within each training budget for both competing surrogate models.
    validation = lhs_gaussian_samples(means, args.validation, seed=31415)
    y_val, validation_s = evaluate(master, names, validation)
    z_val = (validation-means)/0.1
    # Recreate the reference design using the same sampler and seed. The
    # distribution comparison itself does not rely on row-by-row pairing.
    propagation = lhs_gaussian_samples(means, len(reference), seed=42)
    z_prop = (propagation-means)/0.1
    rows, predictions = [], {}
    print(f"Reference: mean={reference.mean():.6f} V, std={reference.std(ddof=1):.6f} V")
    print("Reference probabilities (%):", " / ".join(f"{p:.4f}" for p in probabilities(reference)))
    print(f"Independent validation: {args.validation} solves in {validation_s:.3f} s", flush=True)
    for n in (50,250,800):
        x = lhs_gaussian_samples(means, n, seed=1000+n)
        y, solve_s = evaluate(master, names, x)
        z = (x-means)/0.1
        for label in ("Linear ridge", "Sparse PCE"):
            start = time.perf_counter()
            if label == "Linear ridge":
                model = RidgeCV(alphas=[1e-8,1e-6,1e-4,.01,.1,1,10]).fit(z,y)
                degree, terms, candidates = 1, len(names), len(names)
            else:
                model = fit_sparse_pce(z,y)
                degree, terms, candidates = model.degree, len(model.terms), model.candidates
            fit_s = time.perf_counter()-start
            start = time.perf_counter()
            sim = np.concatenate([model.predict(z_prop[i:i+4096]) for i in range(0,len(z_prop),4096)])
            pred_s = time.perf_counter()-start
            pred = model.predict(z_val)
            row = dict(model=label,n_train=n,degree=degree,terms=terms,candidates=candidates,
                       solve_s=solve_s,fit_s=fit_s,predict_s=pred_s,
                       **metrics(y_val,pred,reference,sim))
            rows.append(row)
            predictions[("PCE" if label=="Sparse PCE" else "Linear")+f"_{n}"] = sim
            print(f"{label:12s} N={n:3d} degree={degree} terms={terms:3d} "
                  f"RMSE={row['rmse_v']:.6g} V NRMSE={row['nrmse']:.4g} "
                  f"std={row['std_v']:.6f} V KS={row['ks']:.5f} "
                  f"train={solve_s+fit_s:.3f}s predict={pred_s:.3f}s",flush=True)
            print("  Probabilities (%):", " / ".join(f"{p:.4f}" for p in probabilities(sim)),flush=True)
            if label == "Sparse PCE":
                print(f"  Analytic PCE mean={model.mean:.6f} V, std={model.std:.6f} V",flush=True)
    with (out/"surrogate_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"surrogate_predictions.npz",reference=reference,**predictions)
    make_figures(reference,predictions,rows,out)
    print("Saved surrogate_metrics.csv, surrogate_predictions.npz, pce_density.png, pce_validation.png")


if __name__ == "__main__":
    main()
