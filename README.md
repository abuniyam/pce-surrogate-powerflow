# Polynomial Chaos Expansion for probabilistic power flow

**Applied uncertainty quantification and surrogate modelling in Python**

This project uses sparse Polynomial Chaos Expansion (PCE) to estimate the behaviour of an electrical distribution network under uncertain demand and renewable generation. The physics model is the IEEE European Low Voltage Test Feeder, solved with OpenDSS.

The objective is to learn a computationally efficient surrogate from a limited number of full-model evaluations, then test its predictions on independent simulations. The same methodology is applicable to other computational engineering problems.

[Start with the demonstration notebook](notebooks/01_pce_demo.ipynb) · [Technical experiment log](docs/experiment-log.md) · [Reproduce the results](docs/reproduce.md)

## Method

![Workflow: uncertain inputs, training power flows, sparse orthogonal polynomial regression, independent validation](docs/figures/workflow.svg)

PCE represents a model response as a weighted sum of orthogonal polynomial basis functions. Hermite polynomials represent standardized Gaussian inputs; Legendre polynomials represent uniform inputs. Latin hypercube sampling generates experimental designs. Sparse regression (Lasso-LARS) and training-only cross-validation select the expansion; linear ridge regression provides a baseline.

## Three case studies

### 1. Sparse PCE: 55 uncertain loads

The published feeder snapshot at 09:26 is reproduced, then each residential active-power demand is varied independently. A sparse PCE predicts the voltage at Bus 899, phase A.

![Held-out voltage RMSE for three training budgets](docs/figures/base_accuracy.svg)

With 250 training power flows, PCE achieves 0.420 mV RMSE on 1,000 unseen scenarios and closely matches a 100,000-sample reference distribution (KS distance 0.00063). This uses 400 times fewer **training** power-flow calls than the distribution reference. The linear baseline is equally accurate here: the response is nearly linear at this operating point.

### 2. Physics-structured PCE: 140 uncertain inputs

Add 55 uncertain power factors and 30 distributed PV outputs. Directly approximating the network-wide maximum voltage performs poorly because different nodes become critical as inputs change. Instead, select critical nodes using training data, fit their individual voltages, and take the maximum of the predictions.

![Comparison of direct and node-wise regression for maximum voltage and overvoltage risk](docs/figures/structured_accuracy.svg)

At 800 training samples, the node-wise PCE reduces maximum-voltage RMSE from 192.35 mV to 2.97 mV (**64.8 times lower**). Four training-selected nodes reproduce the exact network maximum in all 10,000 fresh validation scenarios. The structured ridge model is also effective, achieving 12.24 mV RMSE. The PCE estimates the observed 5.21% overvoltage probability correctly, with five missed events and five false alarms.

### 3. Parametric PCE: changing operating conditions

Extend the input space with two deterministic parameters: upstream voltage and a PV output multiplier. A single 142-coordinate model predicts voltage risk across operating settings without retraining.

![Pooled voltage RMSE and example risk estimate across operating settings](docs/figures/parametric_accuracy.svg)

With 1,600 training power flows, the mixed PCE achieves 24.75 mV pooled RMSE versus 132.67 mV for ridge across 28,000 held-out power flows at 14 settings. It agrees with the empirical 5% risk-screen decision at all 14 tested settings (ridge: 13/14). This is validation at selected settings, not a certified hosting-capacity assessment.

## Quick start

Python 3.10+ recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_ieee_lv_feeder.py
python scripts/prepare_paper_baseline.py
python -m pytest -q
jupyter lab notebooks/01_pce_demo.ipynb
```

Run the notebook cells in order. The demonstration uses just 250 training and 1,000 validation power flows; it does not require the full 100,000-sample reference. For complete benchmark commands see [reproduction instructions](docs/reproduce.md).

## Repository guide

| Path | Purpose |
|---|---|
| [notebooks/](notebooks/) | Short, guided PCE demonstration |
| [src/pce_powerflow/](src/pce_powerflow/) | Power-flow interface, uncertainty sampling and surrogate algorithms |
| [scripts/](scripts/) | Reproducible experiments and diagnostics |
| [tests/](tests/) | Unit tests |
| [docs/](docs/) | Figures, methodology and detailed experimental record |

## Scope and limitations

Results are from a single feeder snapshot, independent input distributions and a synthetic PV placement. Untruncated Gaussian demand can produce negative draws; this follows the reproduction assumptions rather than a physical demand forecast. The illustrative 207–253 V screens are not a grid-code compliance assessment. Timing depends on hardware and distinguishes training from inference. The model is not validated for arbitrary feeder layouts, correlated PV, annual operation or thermal limits.

**Reference:** [Published PCE study and feeder operating point](https://pure.tue.nl/ws/files/61098843/PDF_of_the_entire_manuscript.pdf). This implementation uses a practical sparse-regression variant rather than an exact reproduction of the published adaptive algorithm. Feeder data are downloaded from the public [OpenDSS test-case mirror](https://github.com/tshort/OpenDSS/tree/master/Distrib/IEEETestCases/LVTestCase). Generated raw simulations are kept local. Figures summarize measured experimental results.

Original code: [MIT License](LICENSE). Third-party feeder data retain their own terms.
