#!/usr/bin/env python3
"""Recover saved benchmark results and create SVG figures without Matplotlib.

No OpenDSS simulations or surrogate fitting are performed here.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
COLORS = ("#64748b", "#d97706", "#0f766e", "#2563eb")
W, H = 880, 500
LEFT, RIGHT, TOP, BOTTOM = 92, 850, 65, 425


def text(x, y, value, anchor="start", size=13, extra=""):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" {extra}>{escape(str(value))}</text>'


def line(x1, y1, x2, y2, color="#e2e8f0", width=1):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"/>'


def polyline(x, y, color, width=2):
    points = " ".join(f"{a:.2f},{b:.2f}" for a,b in zip(x,y))
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>'


def start(title, xlabel, ylabel):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, Helvetica, sans-serif" fill="#172334">',
            text(LEFT, 29, title, size=20, extra='font-weight="bold"'),
            text((LEFT+RIGHT)/2, 478, xlabel, "middle", 15),
            text(25, (TOP+BOTTOM)/2, ylabel, "middle", 15,
                 f'transform="rotate(-90 25 {(TOP+BOTTOM)/2})"')]


def finish(parts, path):
    parts += [line(LEFT, TOP, LEFT, BOTTOM, "#64748b"),
              line(LEFT, BOTTOM, RIGHT, BOTTOM, "#64748b"), "</g></svg>"]
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved {path.name}")


def density(data):
    keys = ["reference", "PCE_50", "PCE_250", "PCE_800"]
    labels = ["OpenDSS / 100,000", "PCE / 50", "PCE / 250", "PCE / 800"]
    arrays = [data[k] for k in keys]
    edges = np.linspace(min(a.min() for a in arrays), max(a.max() for a in arrays), 80)
    densities = [np.histogram(a, bins=edges, density=True)[0] for a in arrays]
    lo, hi = float(edges[0]), float(edges[-1])
    ymax = 1.12*max(d.max() for d in densities)
    sx = lambda x: LEFT+(np.asarray(x)-lo)/(hi-lo)*(RIGHT-LEFT)
    sy = lambda y: BOTTOM-np.asarray(y)/ymax*(BOTTOM-TOP)
    parts = start("Voltage probability density | Bus 899, phase A",
                  "Voltage magnitude (V)", "Probability density (1/V)")
    for v in np.linspace(lo,hi,7):
        x=float(sx(v))
        parts.extend([line(x,TOP,x,BOTTOM), text(x,BOTTOM+22,f"{v:.2f}","middle")])
    for v in np.linspace(0,ymax,6):
        y=float(sy(v))
        parts.extend([line(LEFT,y,RIGHT,y),text(LEFT-10,y+4,f"{v:.2f}","end")])
    for i, (d,label,color) in enumerate(zip(densities,labels,COLORS)):
        x=np.repeat(edges,2)[1:-1]
        y=np.repeat(d,2)
        parts.append(polyline(sx(x),sy(y),color,2.7 if i==0 else 1.8))
        lx=LEFT+12+i*188
        parts.extend([line(lx,48,lx+23,48,color,2.5),text(lx+29,52,label,size=12)])
    finish(parts,OUT/"pce_density.svg")


def validation(rows):
    groups=["Linear ridge","Sparse PCE"]
    nvals=sorted({int(r["n_train"]) for r in rows})
    vals=[max(float(r["rmse_v"]),1e-15) for r in rows]
    low=math.floor(math.log10(min(vals)))
    high=math.ceil(math.log10(max(vals)))
    if low==high:
        high+=1
    sx=lambda x: LEFT+(np.log10(x)-math.log10(nvals[0]))/(math.log10(nvals[-1])-math.log10(nvals[0]))*(RIGHT-LEFT)
    sy=lambda y: BOTTOM-(np.log10(y)-low)/(high-low)*(BOTTOM-TOP)
    parts=start("Independent prediction error versus training budget",
                "Training power-flow evaluations (log scale)", "Validation RMSE (V, log scale)")
    for n in nvals:
        x=float(sx(n))
        parts.extend([line(x,TOP,x,BOTTOM),text(x,BOTTOM+22,n,"middle")])
    for k in range(low,high+1):
        y=float(sy(10.0**k))
        parts.extend([line(LEFT,y,RIGHT,y),text(LEFT-10,y+4,f"1e{k}","end")])
    for i,(label,color) in enumerate(zip(groups,(COLORS[0],COLORS[3]))):
        r=sorted([r for r in rows if r["model"]==label],key=lambda r:int(r["n_train"]))
        x=sx([int(a["n_train"]) for a in r])
        y=sy([max(float(a["rmse_v"]),1e-15) for a in r])
        parts.append(polyline(x,y,color,2.5))
        for a,b in zip(x,y):
            parts.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="5" fill="{color}" stroke="white" stroke-width="1"/>')
        lx=LEFT+12+i*188
        parts.extend([line(lx,48,lx+23,48,color,2.5),text(lx+29,52,label,size=12)])
    finish(parts,OUT/"pce_validation.svg")


def main():
    with (OUT/"surrogate_metrics.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    expected={(m,n) for m in ("Linear ridge","Sparse PCE") for n in (50,250,800)}
    if len(rows)!=6 or {(r["model"],int(r["n_train"])) for r in rows}!=expected:
        raise ValueError("Incomplete benchmark metrics; expected six model/budget combinations")
    print("Recovered benchmark metrics")
    print(f'{"Model":<14} {"N":>5} {"Degree":>6} {"Terms":>6} {"RMSE (V)":>12} {"NRMSE %":>10} {"KS":>9} {"Train s":>10} {"Predict s":>10}')
    for r in rows:
        print(f'{r["model"]:<14} {int(r["n_train"]):5d} {int(r["degree"]):6d} {int(r["terms"]):6d} '
              f'{float(r["rmse_v"]):12.6g} {100*float(r["nrmse"]):10.4f} {float(r["ks"]):9.5f} '
              f'{float(r["solve_s"])+float(r["fit_s"]):10.3f} {float(r["predict_s"]):10.3f}')
    with np.load(OUT/"surrogate_predictions.npz",allow_pickle=False) as data:
        keys=["reference"]+[f"{model}_{n}" for model in ("Linear","PCE") for n in (50,250,800)]
        if any(data[k].shape!=(100000,) or not np.isfinite(data[k]).all() for k in keys):
            raise ValueError("Incomplete or invalid saved predictions")
        print("Verified all seven 100,000-sample voltage arrays.")
        density(data)
    validation(rows)


if __name__ == "__main__":
    main()
