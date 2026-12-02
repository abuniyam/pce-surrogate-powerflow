#!/usr/bin/env python3
"""Run a Latin-hypercube probabilistic power-flow reference study."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, qmc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pce_powerflow.power_flow import compile_snapshot, set_load_kw, voltage_at_node_v  # noqa: E402


def load_baseline_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 55 or {r["load_name"].lower() for r in rows} != {f"load{i}" for i in range(1, 56)}:
        raise ValueError(f"Expected exactly 55 distinct feeder loads in {path}")
    if any(r.get("profile_row") != "566" for r in rows):
        raise ValueError("Stale baseline. Run python scripts/prepare_paper_baseline.py first.")
    names = [row["load_name"] for row in rows]
    means = np.asarray([float(row["mean_kw"]) for row in rows], dtype=float)
    return names, means


def lhs_gaussian_samples(
    means_kw: np.ndarray,
    n_samples: int,
    *,
    std_kw: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Generate independent Gaussian samples via Latin hypercube sampling."""
    sampler = qmc.LatinHypercube(d=len(means_kw), seed=seed)
    u = sampler.random(n=n_samples)

    # Guard against exact 0/1 before applying the inverse normal CDF.
    eps = np.finfo(float).eps
    u = np.clip(u, eps, 1.0 - eps)

    z = norm.ppf(u)
    return means_kw[None, :] + std_kw * z


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--std-kw", type=float, default=0.1)
    parser.add_argument("--node", default="899.1")
    parser.add_argument(
        "--master",
        type=Path,
        default=ROOT / "data/European_LV_Test_Feeder/Master_snapshot.dss",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "data/European_LV_Test_Feeder/baseline_loads_0926.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/lhs_reference_peak_2000.csv",
    )
    args = parser.parse_args()

    if args.samples < 2:
        raise ValueError("--samples must be at least 2")
    if args.std_kw < 0:
        raise ValueError("--std-kw must be non-negative")
    if not args.baseline.exists():
        raise FileNotFoundError(
            f"Baseline file not found: {args.baseline}. "
            "Run python scripts/prepare_paper_baseline.py first."
        )

    load_names, means = load_baseline_csv(args.baseline)
    samples = lhs_gaussian_samples(
        means,
        args.samples,
        std_kw=args.std_kw,
        seed=args.seed,
    )

    negative_draws = int(np.sum(samples < 0.0))
    scenarios_with_negative = int(np.sum(np.any(samples < 0.0, axis=1)))

    dss = compile_snapshot(args.master)
    voltages = np.empty(args.samples, dtype=float)

    start = time.perf_counter()
    for i, sample in enumerate(samples):
        set_load_kw(dss, load_names, sample, power_factor=0.95)
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(f"Power flow did not converge for sample {i}")
        voltages[i] = voltage_at_node_v(dss, args.node)

        done = i + 1
        if done == 1 or done % max(1, args.samples // 10) == 0:
            print(f"{done:>7}/{args.samples} power flows completed")

    elapsed = time.perf_counter() - start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = args.output
    if args.samples != 2000 and output.name == "lhs_reference_peak_2000.csv":
        output = output.with_name(f"lhs_reference_peak_{args.samples}.csv")

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "voltage_v"])
        writer.writerows((i + 1, value) for i, value in enumerate(voltages))

    q05, q50, q95 = np.quantile(voltages, [0.05, 0.50, 0.95])

    print("\nLHS probabilistic power-flow summary")
    print("-" * 48)
    print(f"Samples       : {args.samples}")
    print(f"Inputs        : {len(load_names)} independent Gaussian loads")
    print(f"Std. dev.     : {args.std_kw:.3f} kW")
    print("Profile row   : 566 (09:26)")
    print("Power factor  : 0.95 (signed Q/P)")
    print(f"Seed          : {args.seed}")
    print(f"Negative draws: {negative_draws} of {samples.size}")
    print(f"Scenarios <0  : {scenarios_with_negative} of {args.samples}")
    print(f"Target        : {args.node}")
    print(f"Mean voltage  : {np.mean(voltages):.4f} V")
    print(f"Std. voltage  : {np.std(voltages, ddof=1):.4f} V")
    print(f"5/50/95 pct.  : {q05:.4f} / {q50:.4f} / {q95:.4f} V")
    print(f"Min / max     : {np.min(voltages):.4f} / {np.max(voltages):.4f} V")
    print(f"Elapsed       : {elapsed:.2f} s")
    print(f"Per power flow: {1000 * elapsed / args.samples:.3f} ms")
    print(f"Saved to      : {output}")


if __name__ == "__main__":
    main()
