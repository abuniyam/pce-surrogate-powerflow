# Sparse Polynomial Chaos Surrogate for Probabilistic LV Power Flow

A portfolio project demonstrating how **Polynomial Chaos Expansion (PCE)** can replace a large number of computationally expensive power-flow evaluations when estimating voltage uncertainty in a low-voltage distribution network.

The project uses the **IEEE European Low Voltage Test Feeder** with OpenDSS as the physics-based simulator and Python for uncertainty propagation, surrogate modelling, validation, and visualization.

## Why this project?

Monte Carlo simulation is a robust way to estimate probabilistic power-system behaviour, but it can require thousands of full model evaluations. This project asks a practical surrogate-modelling question:

> How accurately can a sparse PCE surrogate reproduce voltage distributions from a nonlinear distribution-network model using far fewer expensive power-flow simulations?

The final benchmark will compare a Monte Carlo reference against sparse PCE models trained with progressively larger experimental designs.

## Planned workflow

1. Reproduce a deterministic IEEE European LV feeder solution.
2. Represent the 55 residential active-power demands as uncertain inputs.
3. Generate a high-sample Monte Carlo reference distribution.
4. Construct sparse non-intrusive PCE surrogates from limited simulator evaluations.
5. Validate on unseen power-flow samples.
6. Compare accuracy, voltage distributions, violation probabilities, and computational cost.

## Repository structure

```text
pce-surrogate-powerflow/
├── data/                 # Benchmark data downloaded from the public source
├── notebooks/            # Exploratory and result notebooks
├── results/              # Generated figures/tables (not raw simulations)
├── scripts/              # Reproducible command-line workflows
├── src/pce_powerflow/    # Reusable Python package
├── tests/                # Lightweight unit tests
├── requirements.txt
└── pyproject.toml
```

## Phase 1: deterministic feeder check

The first milestone is intentionally simple: download the benchmark, solve one snapshot power flow, and inspect the voltage at a selected node.

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download the IEEE European LV feeder

```bash
python scripts/fetch_ieee_lv_feeder.py
```

The script downloads the benchmark files directly from the public `tshort/OpenDSS` mirror into `data/European_LV_Test_Feeder/` and creates a lightweight `Master_snapshot.dss` for one-shot calculations. The benchmark itself is **not** committed to this repository.

### 3. Run a deterministic snapshot

```bash
python scripts/run_deterministic.py
```

By default, the script reports convergence, circuit size, load count, and the voltage at node `899.1` if that node exists. A different node can be supplied:

```bash
python scripts/run_deterministic.py --node 906.1
```

## Phase 2: published 09:26 operating point\n\nPrepare the 55 household mean demands used in the published base scenario:\n\n    python scripts/prepare_paper_baseline.py\n\nThen rerun the deterministic check:\n\n    python scripts/run_deterministic.py\n\nWhen the generated baseline CSV is present, the script automatically applies those 55 values and reports phase A at Bus 899 (OpenDSS node 899.1). The base uncertainty model is 55 independent Gaussian active-power demands with standard deviation 0.1 kW and constant power factor 0.95.\n## Technology

- Python
- OpenDSSDirect.py / DSS-Extensions
- NumPy / pandas / SciPy
- scikit-learn
- Chaospy
- Matplotlib

## Research direction

The surrogate stage will focus on a **high-dimensional sparse PCE** rather than a toy low-dimensional example. With 55 uncertain loads, the number of candidate polynomial terms grows rapidly with order, making basis truncation and sparse regression central to the exercise.

The final README will include the main quantitative results once the benchmark has been run and validated.

## Data provenance

The IEEE European Low Voltage Test Feeder files are obtained from the public OpenDSS test-case mirror:

`tshort/OpenDSS/Distrib/IEEETestCases/LVTestCase`

The downloader records the source location. Please consult the upstream project and IEEE/EPRI material for the applicable benchmark terms and attribution.

## Status

**In development — Phase 2: reproduce the published 09:26 operating point.**

## License

The original code in this repository is released under the MIT License. Third-party benchmark data retain their original terms and are not covered by this repository's MIT License.
