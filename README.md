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

## Phase 2: published 09:26 operating point

Prepare the 55 household mean demands used in the published base scenario:

    python scripts/prepare_paper_baseline.py

Then rerun the deterministic check:

    python scripts/run_deterministic.py

When the generated baseline CSV is present, the script automatically applies those 55 values and reports phase A at Bus 899 (OpenDSS node 899.1). The base uncertainty model is 55 independent Gaussian active-power demands with standard deviation 0.1 kW and constant power factor 0.95.
The profile samples are indexed by their **one-based file row**: row 566 (09:26), total demand 57.358 kW. An initial zero-based extraction accidentally used row 567; the peak-demand diagnostic resolved the discrepancy. The verified deterministic Bus 899 voltages at row 566 are 250.3652, 238.4211 and 253.4136 V on phases A, B and C respectively. The scripts explicitly enforce Q = P tan(arccos(0.95)), including signed Gaussian draws.

Methodological reference: [published PCE study](https://pure.tue.nl/ws/files/61098843/PDF_of_the_entire_manuscript.pdf).

## Phase 3: probabilistic reference

Run the 2,000-sample smoke test after preparing the corrected baseline:

    python scripts/run_lhs_reference.py

Generate the 100,000-sample LHS reference:

    python scripts/run_lhs_reference.py --samples 100000

Corrected results are saved to results/lhs_reference_peak_2000.csv and results/lhs_reference_peak_100000.csv, separately from the earlier exploratory results. Untruncated Gaussian samples may be negative; they represent signed injections and are counted explicitly. This is a reproduction assumption, not a claim that household consumption is normally distributed in reality.

### Measured full-model reference

The corrected 100,000-sample run on a Mac (single process, seed 42) completed all solves in 310.32 s (3.103 ms/evaluation). Bus 899 phase A: mean 250.3657 V, standard deviation 0.2095 V, 5th/95th percentiles 250.0215/250.7097 V. Negative Gaussian draws: 658,188/5,500,000, affecting 99,960/100,000 scenarios. These statistics were reported by the local run; raw samples remain local.

## Phase 4: sparse surrogate comparison

    python scripts/run_surrogate_benchmark.py

The initial implementation uses orthonormal Hermite products, hyperbolic truncation q=0.8, degree search 1–3 and training-only five-fold Lasso-LARS cross-validation. This is a practical variant rather than an exact implementation of the cited paper's degree 1–6 BASPC algorithm. The training budgets are 50, 250 and 800 evaluations, each compared with a regularized linear model on the identical design. A separate 1,000-sample validation design assesses pointwise accuracy; the existing 100,000-sample reference is reused for distribution comparisons. Timing separates training solves, fitting and surrogate propagation; independent validation is an additional shared cost. Generated metrics and figures are kept locally. The numerical benchmark saves CSV and NPZ outputs without loading plotting libraries. To recover the metrics and create standalone SVG figures without Matplotlib or rerunning the solver, run:

    python scripts/plot_surrogate_results.py

## Technology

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

**In development — Phase 4: full-model reference completed; surrogate validation in progress.**

## License

The original code in this repository is released under the MIT License. Third-party benchmark data retain their original terms and are not covered by this repository's MIT License.
