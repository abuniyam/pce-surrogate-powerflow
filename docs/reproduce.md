# Reproducing the experiments

The [main README](../README.md) is the portfolio summary. The [experiment log](experiment-log.md) preserves methodology, diagnostics, assumptions, and measured results.

Run these commands from the repository root after installing the dependencies in requirements.txt.

## Quick demonstration

```bash
python scripts/fetch_ieee_lv_feeder.py
python scripts/prepare_paper_baseline.py
python -m pytest -q
jupyter lab notebooks/01_pce_demo.ipynb
```

The notebook deliberately uses a smaller independent validation set rather than the published full benchmark. Its numbers may therefore differ slightly. It requires the downloaded feeder and prepared baseline. No precomputed simulations are required.

## Case 1: full sparse PCE benchmark

```bash
python scripts/run_deterministic.py
python scripts/run_lhs_reference.py --samples 100000
python scripts/run_surrogate_benchmark.py
python scripts/plot_surrogate_results.py
```

The 100,000-sample reference is required for the full benchmark but not for the quick notebook.

## Case 2: mixed-input and structured PCE

```bash
python scripts/run_der_reference.py --samples 10000 --source-pu 1.025
python scripts/run_der_surrogate.py --source-pu 1.025
python scripts/audit_der_critical_nodes.py
python scripts/run_der_structured_voltage.py
```

The structured benchmark uses fresh independent validation draws and automatically selects critical nodes from its own training data. The direct and structured comparisons use the same held-out scenarios.

## Case 3: decision-augmented PCE

```bash
python scripts/run_der_planning_surrogate.py
```

The resulting archive stores reusable coefficients and paired reference predictions. Further frontier screening is experimental and not required for the portfolio.

Generated CSV, NPZ and plot files remain under the locally ignored results directory. The figures in docs/figures summarize measured runs and do not require downloading large archives. Regression fits can generate numerical-library warnings on some systems; the reported ridge audit independently reproduced the final 800-sample node-wise result. See the experiment log for details.
