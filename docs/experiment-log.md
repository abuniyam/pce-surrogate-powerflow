# Archived experimental record

This preserves the detailed development README at the end of the numerical experiments, including exploratory branches and pending extensions. For the curated portfolio, see the [main README](../README.md).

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

### Measured surrogate results

All six models were evaluated on the same independent 1,000-sample validation design. The 100,000-point distribution comparison uses the reference sampling design (seed 42). The following results were reported by a completed local Mac run and recovered from the saved numerical benchmark.

| Model | Training solves | Degree | Active nonconstant terms | Validation RMSE (mV) | NRMSE (%) | KS distance | Construction (s) | 100k prediction (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear ridge | 50 | 1 | 55 | 77.0491 | 37.1210 | 0.02011 | 0.168 | 0.007 |
| Sparse PCE | 50 | 1 | 44 | 73.8124 | 35.5616 | 0.02459 | 0.244 | 0.033 |
| Linear ridge | 250 | 1 | 55 | 0.418971 | 0.2019 | 0.00064 | 0.788 | 0.007 |
| Sparse PCE | 250 | 1 | 55 | 0.419544 | 0.2021 | 0.00063 | 1.047 | 0.038 |
| Linear ridge | 800 | 1 | 55 | 0.387964 | 0.1869 | 0.00057 | 2.510 | 0.006 |
| Sparse PCE | 800 | 2 | 99 | 0.386583 | 0.1862 | 0.00057 | 3.099 | 0.052 |

NRMSE is normalized by the standard deviation of the held-out voltage response. Construction includes training power flows and regression fitting, but not the shared independent validation runs. Timings are rounded, specific to this machine and experiment, and exclude data preparation.

**Key finding:** At this operating point and uncertainty level, first-order models already capture the voltage response with high accuracy. The 250-sample ridge model is marginally more accurate than the corresponding sparse PCE and faster to evaluate. The 800-sample PCE improves RMSE by only 0.36% over ridge, despite retaining more terms. At 50 training solves, good marginal distribution agreement does not imply good pointwise prediction: NRMSE remains above 35%.

At N=250 the PCE uses 400 times fewer training power-flow calls than the 100,000-sample reference; its construction plus propagation takes approximately 1.085 s versus 310.32 s for the reference (about 286x, excluding shared validation). These are different computational workflows, not an assertion of equivalent accuracy for every possible output or operating condition.

### Limitations and precision audit

The untruncated Gaussian model generates negative individual demands in almost every scenario. The reported accuracy concerns one voltage output at one operating point, one training design per budget, and a narrow uncertainty range. Hyperbolic truncation with q=0.8 excludes pairwise interactions at degree 2; higher-order interactions have not been comprehensively tested. Sub-millivolt differences may also depend on power-flow solver convergence tolerance and warm-start history.

To check the last issue independently, without changing the saved benchmark or rerunning the 100,000-sample reference:

    python scripts/audit_solver_precision.py

This compares default and tighter solver tolerances on 1,000 identical held-out scenarios, and checks whether reversing the scenario order changes the tight-tolerance solutions.

## Phase 5: energy-transition extension (140 independent inputs)

The independent-PV scenario in Ni et al. (2017), Section IV, motivates this extension: 55 Gaussian load demands (0.1 kW standard deviation), 55 uniform lagging power factors (0.85–0.95), and 30 uniform PV outputs (±10% of reference output). Each PV is a separate single-phase unity-PF generator at its host load's bus/phase. Exact published PV placement and output are not provided; this experiment uses a reproducible synthetic layout and reference powers drawn uniformly from 1–5 kW (layout seed 2026). The 09:26 snapshot, Gaussian signed-demand convention and inherited OpenDSS load model are retained; solver tolerance is tightened to 1e-9 for this extension only. There is no inverter control or weather correlation yet.

First verify the physics and 1,000-sample smoke test:

    python scripts/run_der_reference.py

Then, if the diagnostic checks pass, generate the larger independent reference:

    python scripts/run_der_reference.py --samples 10000

Compare the multi-output ridge and mixed PCE surrogates:

    python scripts/run_der_surrogate.py

The new outputs are Bus 899 phase-A voltage, minimum and maximum LV phase-node voltage, total circuit real-power loss (kW), and transformer primary import (kW; negative is export). The voltage event screens use 207 and 253 V (illustrative 230 V ±10% snapshot thresholds), not a statutory compliance assessment; the test feeder's transformer nominal voltage is 416 V line-to-line. Results are saved under distinct der_* CSV/NPZ filenames, with the layout and paired reference samples retained.

The mixed PCE uses normalized probabilists' Hermite polynomials for normal coordinates and sqrt(2n+1) times Legendre polynomials for uniform coordinates on [-1,1]. It compares first order with a targeted quadratic dictionary: all univariate terms, each load/PF interaction, co-located load/PV and PF/PV interactions, and all PV/PV pairs. The 30-PV dictionary contains 830 nonconstant candidate terms. Five-fold training-only Lasso-LARS CV selects degree and penalty. This is a deliberately restricted physics-guided dictionary, not the paper's exact BASPC method or an exhaustive quadratic basis. All reference scenarios are held out from training; the same reference is used for paired prediction errors and distribution comparison. Per-output fitting and prediction times exclude the shared training solve time, which is listed separately.

The CLI supports other PV counts (1–55); use matching --pv-count and --reference-samples for the surrogate script. Correlated PV, EVs, heat pumps, thermal limits and hosting-capacity optimization are future work. The original 55-dimensional results and scripts are unchanged.

### Initial DER results (1,000 scenarios)

The local 30-PV experiment completed 1,000 converged solves in 1.430 s. Scheduled central load and PV output were 57.358 and 92.326 kW, respectively.

| Output | Mean | Std. dev. | P05 | P95 |
|---|---:|---:|---:|---:|
| Bus 899 A voltage (V) | 257.8033 | 0.3767 | 257.1754 | 258.4417 |
| Minimum LV voltage (V) | 244.2595 | 0.3258 | 243.7351 | 244.8231 |
| Maximum LV voltage (V) | 258.2551 | 0.2852 | 257.8221 | 258.7662 |
| Circuit active loss (kW) | 1.3850 | 0.0775 | 1.2569 | 1.5124 |
| Transformer primary import (kW) | -29.7367 | 1.2580 | -31.7772 | -27.6752 |

All sampled scenarios exceeded the 253 V snapshot screen and exported through the transformer; none fell below 207 V. These observations refer only to this layout and operating point. Negative load draws: 6,583/55,000.

A power balance check remains necessary: scheduled net demand plus mean circuit losses is approximately -33.583 kW, whereas measured mean transformer import is -29.737 kW. Before interpreting the difference, inspect realized load/generator terminal powers (which may differ from setpoints) and the circuit loss scope. The following diagnostic also sweeps the PV output multiplier at the central operating point, keeping the installation layout fixed:

    python scripts/audit_der_power_balance.py

This diagnostic does not overwrite existing reference files.

### Verified central power balance and voltage-risk extension

The local terminal-power audit closed the power balance to the displayed precision at all five tested PV outputs. Realized PV matched its scheduled output; realized loads differed from the nominal load setpoints, consistent with the inherited voltage-dependent OpenDSS load behavior. The exact load-model transition mechanism has not been separately audited.

| PV output scale | Actual load (kW) | Actual PV (kW) | Circuit loss (kW) | Transformer import (kW) | Max LV voltage (V) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 58.823 | 0.000 | 2.337 | 61.160 | 254.433 |
| 0.25 | 59.192 | 23.081 | 1.681 | 37.792 | 255.158 |
| 0.50 | 59.735 | 46.163 | 1.317 | 14.889 | 255.925 |
| 0.75 | 60.468 | 69.244 | 1.227 | -7.549 | 256.693 |
| 1.00 | 61.204 | 92.326 | 1.382 | -29.741 | 258.088 |

Even the central zero-PV case exceeds the illustrative 253 V threshold. The inherited source setpoint is 1.05 pu. We therefore retain the original experiment and introduce a separate sensitivity study of hypothetical upstream source setpoints (1.05, 1.025, 1.00 pu) and PV output scales from 0 to 1 in steps of 0.1, with additional hypothetical stress points 1.25 and 1.5. Scaling beyond unity is an output/capacity scenario, not an assertion that existing inverters can exceed their ratings. Source setpoint changes are not assumed to be available physical transformer tap positions.

    python scripts/run_der_voltage_risk.py

The same 1,000 independent-input LHS draws (seed 4201) are reused across all settings to reduce sampling variation between comparisons. The joint empirical voltage violation probability is screened against a hypothetical 5% risk criterion. Highest tested feasible output, if any, is a discrete screening result, not a continuous optimum or statistically certified hosting capacity. No thermal constraints, annual operating scenarios, grid-code compliance or upstream voltage-control feasibility are implied. The original source/master and existing benchmark files are not changed.

### Measured 39,000-solve voltage-risk screen

The local run completed in 49.256 s using 1,000 common LHS scenarios per setting. At 1.05 pu every tested output, including zero PV, violated the voltage screen in all sampled scenarios. At 1.025 pu, 92.326 kW (scale 1.0) had 4.3% empirical overvoltage risk, and 115.407 kW (scale 1.25) had 100%. At 1.00 pu the highest tested output of 138.489 kW (scale 1.5) had no observed violations; this is a tested lower bound on the maximum feasible output in this screening exercise, not a capacity limit. No sampled undervoltage occurred at any setting. The loss minimum on the tested grid was at scale 0.7 for all three settings.

The near-boundary case (1.025 pu, full 30-PV layout) is selected for independent surrogate validation. Run a fresh 10,000-point LHS reference (seed 42, distinct from screening seed 4201) and fit the two surrogate models using independent training designs:

    python scripts/run_der_reference.py --samples 10000 --source-pu 1.025
    python scripts/run_der_surrogate.py --source-pu 1.025

The original 1.05 pu case remains the default. Alternate setpoints have separate filenames and source-voltage metadata. The benchmark reports paired event misclassification fractions (missed violations and false alarms as percentages of all reference scenarios), marginal risk, and joint voltage risk. The selected case tests the accuracy of predictions near the voltage threshold, rather than relying on trivial 0% or 100% risk estimates. The 10,000-point design is a holdout, not used to select regression hyperparameters. These are snapshot estimates; no formal confidence guarantee or thermal feasibility is claimed.

### Near-boundary surrogate result and diagnostic

At source 1.025 pu and scheduled PV output 92.326 kW, the local 10,000-sample reference completed in 13.547 s. Maximum LV voltage: mean 252.4654 V, standard deviation 0.3021 V, P95 253.0082 V. The observed joint voltage violation frequency was 5.26% (526 cases, all overvoltage). This exceeds the experimental 5% screen, whereas the earlier 1,000-sample screen gave 4.3%; neither establishes the true risk exactly.

At 800 training samples, direct ridge and mixed PCE estimates of joint voltage risk were 1.63% and 0.75%, respectively. Ridge missed 391 of the 526 violations and generated 28 false alarms; PCE missed 453 and generated 2 false alarms. Both would make an incorrect feasibility decision relative to this finite reference. The remaining per-output metrics are retained in the local benchmark CSV.

One hypothesis is that direct regression on the maximum of many node voltages smooths changes in the active critical node. The following diagnostic prints the existing benchmark metrics and replays the saved 10,000-scenario design to count critical nodes, near-ties and threshold exceedances:

    python scripts/audit_der_critical_nodes.py

This is exploratory, not proof of the cause or a new independent validation. A revised model must choose critical nodes using training/development data and be evaluated on fresh holdout scenarios, with missed violations and risk estimation error reported. No existing results are overwritten.

### Critical-node diagnostic results and structured-surrogate experiment

The replay of the 10,000-scenario diagnostic design reproduced Vmax to within 3.24e-9 V. Only four of 2,718 LV phase nodes attained the maximum (906.1: 7,171; 835.3: 2,426; 780.3: 388; 619.3: 15). Three of these were the maximizing nodes for all 526 overvoltage scenarios, although 97 nodes individually exceeded 253 V at least once. This supports, but does not establish by itself, the critical-node switching explanation for direct maximum-voltage regression errors.

At 800 training samples, mixed PCE reduced fixed-node voltage RMSE from 12.136 to 2.884 mV and minimum-voltage RMSE from 12.060 to 4.030 mV. Direct maximum-voltage RMSE remained approximately 0.19 V for both methods. Loss and transformer power errors were nearly equal.

The next experiment fits separate models to individual critical-node voltages and takes their maximum after prediction. Candidate nodes are selected independently for each training budget solely from the training voltage matrix (union of all exact row maxima, including ties); no node names from the earlier diagnostic are hard-coded. Direct ridge and mixed PCE are refitted on identical training samples for fair comparison. The four methods share a fresh 10,000-scenario LHS holdout (seed 73021, not the earlier seed 42). The experiment measures overvoltage only; undervoltage occurrence is reported separately. An oracle screening check compares the exact selected-node maximum against the network-wide maximum on the fresh holdout to distinguish omitted-node risk from regression error. This check is diagnostic, not used to select nodes.

    python scripts/run_der_structured_voltage.py

The run saves paired predictions, selected node names, per-node model degree/terms and timings, risk and error metrics in new structured-result files. Training solve time is shared across methods; model fit and prediction time are separate. Candidate coverage and risk estimates are specific to this scenario, not guaranteed across other source voltages, PV layouts or operating points. Original reference and benchmark files are preserved.

### Structured surrogate results (fresh independent validation)

The uploaded local metrics and all saved prediction arrays were independently checked: RMSE, KS, and paired event classification agree with the reported CSV; all numerical arrays are finite. The new reference (seed 73021) contains 521 overvoltage scenarios in 10,000, with no undervoltage (minimum observed LV voltage 237.076 V). Reference P95 is 253.007649 V; reference runtime 15.038 s.

| Training solves | Structure | Regression | RMSE (mV) | NRMSE (%) | Predicted risk (%) | Missed (%) | False alarms (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 250 | Direct | Ridge | 247.734 | 82.093 | 3.37 | 3.66 | 1.82 |
| 250 | Direct | PCE | 212.516 | 70.423 | 0.77 | 4.61 | 0.17 |
| 250 | Node-wise | Ridge | 16.277 | 5.394 | 5.26 | 0.13 | 0.18 |
| 250 | Node-wise | PCE | 16.053 | 5.320 | 5.23 | 0.15 | 0.17 |
| 800 | Direct | Ridge | 193.890 | 64.251 | 1.57 | 3.93 | 0.29 |
| 800 | Direct | PCE | 192.346 | 63.739 | 0.57 | 4.65 | 0.01 |
| 800 | Node-wise | Ridge | 12.242 | 4.057 | 5.24 | 0.09 | 0.12 |
| 800 | Node-wise | PCE | 2.968 | 0.984 | 5.21 | 0.05 | 0.05 |

At N=800, the four training-selected nodes reproduce the exact reference maximum in all 10,000 cases. At N=250, three selected nodes omit the actual maximum in 16 cases (maximum gap 0.1623 V), but miss no exact-voltage exceedance events. Node-wise quadratic PCE improves RMSE 64.8x over direct PCE, and 4.1x over node-wise ridge. Its error P95 is 5.806 mV, maximum absolute error 11.099 mV, and its 5 missed and 5 false-positive classifications all lie within 7.618 mV of the threshold. Matching the aggregate 5.21% risk does not mean every scenario is classified correctly.

Timing is machine-specific. For N=800 node-wise PCE, training, fitting, and prediction take 1.204, 6.922, and 0.096 s, respectively: about 1.83x faster including construction than the 15.038 s reference, or 156x for inference alone. The 250-sample node-wise ridge takes 0.408 s including construction and prediction (36.9x), with predicted risk 5.26%. Both identify the reference case as empirically infeasible; the cheaper model is competitive for screening.

All captured fitting warnings occurred in ridge fits (three per individual model; none in PCE). The exact warning text and numerical-library versions were not retained in the uploaded results. The following diagnostic recreates the 1,050 training solves, records complete warnings and compares RidgeCV against an independent centered SVD leave-one-out implementation on the existing reference inputs:

    python scripts/audit_structured_ridge.py

The diagnostic does not change benchmark results. The reported final audit block (N=800, node 906.1 and node-wise maximum) selected alpha=0.1 in both implementations; the recreated RidgeCV maximum exactly matched saved predictions and the independent SVD maximum differed by only 3.05e-11 V (risk 5.240%, RMSE 12.242 mV). This establishes numerical agreement for the reported result, not the root cause of the warnings or the unreported audit blocks. The observed performance is limited to this snapshot and layout, and should not be generalized to other planning settings without fresh training and validation. No formal certification of the 5% risk boundary is claimed.

## Phase 6: decision-augmented structured voltage surrogate

The preceding models were trained at a fixed PV output and source voltage. This experiment extends the input space to 142 coordinates: 140 independent random variables and two deterministic decision variables (hypothetical source voltage 1.00–1.05 pu and scheduled PV output multiplier 0–1.8 for the fixed 30-host layout). Legendre coordinates on the two decision ranges describe a training measure, not a probability distribution over actual planning choices. The stochastic distribution is conditional on each fixed decision. Multipliers above one represent hypothetical scaled output, not exceeding actual inverter ratings.

One training design of 1,600 simulations selects the union of maximum-voltage nodes from training data and trains node-wise ridge (independent SVD LOOCV) and adaptive sparse mixed PCE. The quadratic dictionary extends the previous 830 terms by the two decisions' first and second powers, their mutual interaction and all 280 decision–uncertainty interactions (1,115 nonconstant terms). No held-out node names are used. Fitting is at one training budget for this initial experiment.

    python scripts/run_der_planning_surrogate.py

Validation uses 14 prespecified fixed decisions and 2,000 fresh common stochastic LHS draws per setting (28,000 solves), including decision-domain edges and the previously identified near-boundary case. Report paired RMSE, estimated overvoltage risk, missed violations and false alarms; exact selected-node maximum versus true maximum diagnoses omitted-node error. Undervoltage is checked with the full model but not predicted by these surrogates. Saved coefficient arrays, basis terms, decision ranges and paired outputs support later reuse. This is a validation step, not an optimization result; do not infer capacity or risk certification from it. Existing benchmark results are unchanged. The inherited signed Gaussian demands, independent PV outputs and snapshot assumptions remain limitations.

### Decision-augmented validation results

The saved model archive and CSV were independently inspected. Reconstructing both sets of polynomial predictions reproduced the saved maxima to within 1.14e-13 V. Recomputed RMSE, KS and risk estimates agree with the CSV. Twelve training-selected nodes (562.3, 604.3, 616.3, 617.3, 618.3, 619.3, 626.3, 633.3, 639.3, 780.3, 835.3, 906.1) reproduce the exact full-network maximum in every one of the 28,000 held-out power flows. No observed undervoltage (minimum 233.346 V). This is empirical coverage of the tested settings, not a proof across the domain.

| Metric across 14 settings | Node-wise ridge | Node-wise PCE |
|---|---:|---:|
| Pooled RMSE (mV) | 132.668 | 24.746 |
| Mean absolute risk error (percentage points) | 1.882 | 0.582 |
| Maximum absolute risk error (percentage points) | 8.10 | 3.10 |
| Correct empirical 5% feasibility decisions | 13/14 | 14/14 |
| Missed violating cases (of 28,000 paired cases) | 525 | 58 |
| False alarms | 364 | 149 |
| Shared training solves (s) | 2.573 | 2.573 |
| Model fitting (s) | 0.294 | 16.541 |
| Prediction at 14 settings (s) | 0.084 | 0.152 |

The 28,000 reference solves took 42.968 s. At 1.00 pu and 161.570 kW, the reference risk was 6.95%, ridge predicted 1.60% (incorrect feasible), PCE 6.10% (correct infeasible). PCE reduced RMSE at all settings, but still has nonzero risk-estimation error. At 1.025 pu and 92.326 kW the new 2,000-sample reference gives 4.35%, versus 5.26% and 5.21% in the earlier two 10,000-sample references, emphasizing finite-sample sensitivity.

### Phase 7: surrogate-assisted conditional hosting frontier

    python scripts/run_der_planning_frontier.py

The script reuses the saved 1,600-solve planning surrogate archive without fitting. It checks all archived predictions, factors the polynomial into stochastic and decision-dependent blocks, and searches 181 PV scales (0–1.8, step 0.01) at ten fixed upstream source-voltage setpoints. It uses a fresh 10,000-point common LHS design (seed 85123) for screening. Each model is screened with the 5% overvoltage threshold and a heuristic 4% target for a margin. The highest feasible tested scale is a discrete result, not a guaranteed global optimum. Selected ridge/PCE candidates at 1.00, 1.025 and 1.0375 pu are deduplicated and then tested with OpenDSS on a separate 10,000-point common LHS design (seed 85124). All choices are frozen before verification. Both voltage limits are checked in OpenDSS; the surrogate models only maximum voltage. No thermal, annual or regulatory feasibility or statistical risk certificate is implied. The 4% margin is not a guarantee. Existing model archives are not changed.

## Technology

- Python
- OpenDSSDirect.py / DSS-Extensions
- NumPy / pandas / SciPy
- scikit-learn
- Chaospy
- Matplotlib

## Research direction

The surrogate stage will focus on a **high-dimensional sparse PCE** rather than a toy low-dimensional example. With 55 uncertain loads, the number of candidate polynomial terms grows rapidly with order, making basis truncation and sparse regression central to the exercise.

Further experiments can test sensitivity to training seeds, solver tolerance, and physically realistic higher-uncertainty operating points.

## Data provenance

The IEEE European Low Voltage Test Feeder files are obtained from the public OpenDSS test-case mirror:

`tshort/OpenDSS/Distrib/IEEETestCases/LVTestCase`

The downloader records the source location. Please consult the upstream project and IEEE/EPRI material for the applicable benchmark terms and attribution.

## Status

**In development — Phase 5: base case completed; mixed-input DER smoke test completed; central power balance verified; voltage-risk screening completed; near-boundary benchmark completed; critical-node switching diagnosed; structured-surrogate validation completed; reported ridge audit numerically consistent; decision-augmented surrogate validated; conditional frontier verification pending.**

## License

The original code in this repository is released under the MIT License. Third-party benchmark data retain their original terms and are not covered by this repository's MIT License.
