# Bayesian Gaussian Process Hyperparameter Inference for Implied Volatility Surfaces

**Author:** Mikhail Semenov

**Degree:** M.Sc. in Mathematics

**Institution:** University of St. Andrews

**Date:** 11 August 2026

---

## 📌 Overview

This repository contains the full codebase and primary manuscript for my dissertation titled **"Bayesian Gaussian Process Hyperparameter Inference for Implied Volatility Surfaces"**.

The project investigates the weak identifiability of the Log-Marginal Likelihood hyperparameter space of financial data using Point-Estimation and Bayesian Hamiltonian Monte Carlo models. The financial data is inherently noisy, thus proposing a challenge for deterministic models that optimise hyperparameters. On the other hand, the Bayesian approach seeks to resolve this instability by acting as a structural regulariser. Across 21 trading days in four market regimes (the March 2020 shock, the 2022 bear market, the 2023 low-volatility bull market and the 2024 expansion), the Bayesian HMC GP produced fewer butterfly arbitrage violations than the point-estimated GP: the number of affected days fell from 13 to 8, and total violations from 941 to 214. It did not produce arbitrage-free surfaces on every day, and out-of-sample accuracy was similar on most days but not all (see Key Empirical Findings below).

---

### 📈 Deterministic Optimization Breakdown vs. Bayesian HMC Regularization

When the competition between GP data fit and complexity penalty leaves a flat, ill-conditioned LML plateau, the optimiser can stop at an arbitrary point on it. On 24 January 2024, the point-estimated surface (left) shows local non-convexities and 2 butterfly violations on the evaluation grid, while the Bayesian HMC posterior-mean surface (right) is smoother and has none:

<p align="center">
  <img src="main_text/Figures/3D_surface_comparison_2024-01-24.png" width="95%" alt="3D Surface Comparison">
</p>

### 📊 Key Empirical Findings: Resolving Optimization Instabilities

| Metric | Point-Estimated GP (L-BFGS-B) | Bayesian HMC GP (NUTS) |
| :--- | :---: | :---: |
| **Clean Calendar Days** | **85.7% (18/21)** | 71.4% (15/21) |
| **Clean Butterfly Days** | 38.1% (8/21) | **61.9% (13/21)** |
| **Dual-Violation Days** | 14.3% (3/21) | **9.5% (2/21)** |

> **Key Takeaway:** The Bayesian HMC GP had fewer butterfly (strike-convexity) violations: 8 affected days instead of 13, and 214 violations in total instead of 941. Calendar violations fell in total (681 to 77) but occurred on more days (6 instead of 3), and HMC still had at least one violation of either kind on 12 of the 21 days (point GP: 13). Out-of-sample IV RMSE was close on most days, but HMC was worse on 8 of 21 dates, most notably 13 March 2020 (0.146 vs 0.028). Per-date figures are in Appendix C of the thesis.

---

## ⚠️ Differences from the Thesis

The code at tag `thesis-v1` produced the published results, but in the places below the thesis text describes it differently. The code is what actually ran. File references are relative to `bayesian-gp-volatility-surface/`.

| # | Topic | Thesis says | Code does | Effect on results |
| :--- | :--- | :--- | :--- | :--- |
| 1 | HMC hyperparameter priors | §5.3.4: log ℓ_k, log ℓ_t, log σ_f ~ N(0, 1); log σ_n ~ N(−3, 1) | ℓ_k ~ Uniform(1, 3), ℓ_t ~ Uniform(0.2, 1.5), log σ_f ~ N(0, 1), log σ_n ~ N(−5, 0.5) (`07_gp_hmc.py:61-68`) | The published posterior plots (3 Mar 2020, 15 Feb 2024) stop sharply at ℓ_K = 1.0 and ℓ_T = 1.5, so the results come from these priors. The point GP has no comparable lower bound on length-scales, so part of HMC's arbitrage advantage may come from the bound rather than from averaging over hyperparameters. **Added after `thesis-v1`:** `08_compare_results.py` also reports a point GP fitted within the same length-scale ranges (`04_gp_point_estimation.py --bounded`), which separates the effect of the bound from the effect of averaging. It has not yet been run on the real data. |
| 2 | NUTS warmup | `num_warmup = 500` | 1000 (`07_gp_hmc.py:83`; `run_all.py` passes no override) | Longer step-size and mass-matrix adaptation. |
| 3 | NUTS target acceptance | δ = 0.80 | 0.95 (`07_gp_hmc.py:110`) | Smaller leapfrog steps. |
| 4 | Mass matrix | Diagonal | Dense (`dense_mass=True`, `07_gp_hmc.py:110`) | Different adaptation; no direct effect on the reported metrics. |
| 5 | Convergence check | Split-R̂ < 1.05 "strictly enforced" | No R̂ or divergence diagnostic is computed anywhere in the pipeline | Convergence of the published chains was not checked by the code. |
| 6 | Noise term at prediction | K_y = K + σ_n² I | HMC predictions add 1e-4 to the diagonal (`08_compare_results.py:30`); fitting adds 1e-6; the point GP gets neither | In standardised units, 1e-4 is about twice the prior-median noise variance, so HMC surfaces get extra smoothing the point GP does not. **Fixed after `thesis-v1`:** predictions now use the same 1e-6 as fitting, so HMC results from the current code differ from the thesis. |
| 7 | Point-GP baseline | Appendix A: `04_gp_point_estimation.py` | `08_compare_results.py:91` looks for `point_fit_<date>.npz`, which no script writes, so it always uses the highest-LML run from `06_restart_sensitivity.py`: 20 single-start fits whose starting points are perturbed with unseeded `np.random` (`06_restart_sensitivity.py:65`) | Every point-GP number in the tables comes from script 06, not 04, and cannot be reproduced exactly. **Fixed after `thesis-v1`:** script 04 now saves its fit and 08 uses it (falling back to 06 with a warning only if it is missing), so point-GP results from the current code differ from the thesis. The 06 restarts are now seeded per run, so the restart table is reproducible. |
| 8 | Arbitrage evaluation grid | §6.3: the sorted unique maturities and strikes | A fixed grid: 30 values of k in [−0.2, 0.2] × 20 values of T in [0.1, 2.0] years (`08_compare_results.py:83-84`) | The longest selected maturity is about 0.49 years, so most of the grid extrapolates beyond the data, and the 14- and 30-day slices (below 0.1 years) are never checked. |
| 9 | Rates and moneyness in arbitrage checks | Not specified | Black-Scholes with r = 0.05 for every date and no dividends (`08_compare_results.py:131,185`); calendar check at fixed spot log-moneyness | With r ≠ 0 the calendar condition should hold at fixed forward moneyness; 5% overstates rates for the 2020 and 2022 dates. |
| 10 | Butterfly finite difference | Divides by ½(ΔK_{i+1} + ΔK_i) | Divides by ΔK_i (`utils.py:66`) | Violation counts are identical (only the sign is counted); the second-derivative values differ slightly. |
| 11 | RMSE | §6.3: RMSE of total implied variance w | RMSE of implied volatility (`08_compare_results.py:126`) | The tables (labelled "IV") are implied-vol RMSE; the §6.3 formula does not describe them. |
| 12 | Maturities and input data | §6.1: 2, 5, 12 and 20 weeks; end-of-day option chains | Maturities closest to 14, 30, 90 and 180 days (`01_ingest_spx.py:107-112`); calls only (`01_ingest_spx.py:85`); CBOE interval-quote files (`quote_datetime` column) | A different maturity set from the one described. |
| 13 | Software versions | Not stated | `requirements.txt` gives minimum versions only. `thesis-v1` points at commit `676c9ae` (December 2026), which added `numpyro` to `requirements.txt` after the thesis was submitted | The exact environment that produced the results is not recorded. |

These are documented rather than fixed so that `thesis-v1` keeps matching the published numbers. Any corrections will come in later versions, with their results reported separately from the thesis.

---

## 📁 Repository Structure

```text
├── bayesian-gp-volatility-surface/         # Source code for data processing & analysis
│   ├── .gitignore
│   ├── data/
│   │   ├── raw/                              # Input CSVs (only the MOCK file is committed)
│   │   └── processed/                        # Intermediate design matrices
│   ├── 01_ingest_spx.py                      # Data ingestor
│   ├── 02_preprocess.py                      # Preprocess
│   ├── 03_prior_model.py                     # Fit the parametric prior
│   ├── 04_gp_point_estimation.py             # Fit point-estimator GP
│   ├── 05_topology_scan.py                   # Topological LML Surface / Visual Diagnostic
│   ├── 06_restart_sensitivity.py             # Restart module to check the best fitting Point-Estimating GP
│   ├── 07_gp_hmc.py                          # Bayesian Inference model
│   ├── 08_compare_results.py                 # OOS RMSE Comparison
│   ├── 09_plots.py                           # Plots
│   ├── run_all.py                            # Main execution script
│   └── utils.py                              # Static Arbitrage calculations
├── main_text/                              # Main text directory
│   ├── Master's Dissertation Final.pdf       # Full text of the dissertation
│   ├── Master's Dissertation Final.tex       # LaTeX source of the dissertation
│   ├── ProofsForAppendixB.pdf                # Manually derived proofs for Appendix B
│   └── Figures                               # Figures used in the main text
├── requirements.txt                        # Python packages requirements
└── README.md                               # Project documentation

```

---

## 🔒 Data Availability & Licensing Notice

> **Note on Proprietary Data:**
> The raw option datasets used in this study are proprietary to the **Chicago Board Options Exchange (CBOE)** and cannot be redistributed under licensing restrictions.

To ensure code reproducibility, a **mock dataset** is included. This synthetic data adheres to the exact schema, data types, and column structures required by the pipeline.

---

## 🚀 Getting Started & Execution

### 1. Prerequisites

Ensure you have **Python 3** installed. From the repository root, install the required packages via:

```bash
pip install -r requirements.txt
```

`requirements.txt` gives minimum versions only; the exact package versions used to produce the thesis results were not recorded.

### 2. Running with Mock Data (For Pipeline Verification)

The scripts use paths relative to `bayesian-gp-volatility-surface/`, so run them from inside that folder. Mock data is provided for one date, 2024-01-24 (`data/raw/SyntheticMock…_2024-01-24.csv`). To run every stage for that date:

```bash
cd bayesian-gp-volatility-surface
D=2024-01-24
python 01_ingest_spx.py --date $D &&
python 02_preprocess.py --date $D &&
python 03_prior_model.py --date $D &&
python 04_gp_point_estimation.py --date $D &&
python 04_gp_point_estimation.py --date $D --bounded &&
python 05_topology_scan.py --date $D &&
python 06_restart_sensitivity.py --date $D &&
python 07_gp_hmc.py --date $D &&
python 08_compare_results.py --date $D &&
python 09_plots.py --date $D
```

Outputs are written to `data/processed/` and `results/`; `08_compare_results.py` reports three rows per date (unbounded point GP, bounded point GP, Bayesian HMC GP). `python run_all.py` runs the same stages for all 21 thesis dates; with only the mock file present, the other 20 dates stop at the ingestion stage because their input files are missing.

### 3. Running with Raw CBOE Data (If Licensed Access Available)

If you hold an institutional license or valid access to raw CBOE data:

1. Place each CBOE CSV in `bayesian-gp-volatility-surface/data/raw/`. The ingestion stage picks up any CSV whose file name contains the date in `YYYY-MM-DD` form.
2. Add each date to the `regime_dates` list in `run_pipeline()` inside `run_all.py` (the 21 thesis dates are already listed).
3. Run the pipeline from inside the code folder:

```bash
cd bayesian-gp-volatility-surface
python run_all.py
```

> **Do not commit CBOE files.** The licence forbids redistribution. `.gitignore` ignores every CSV in `data/raw/` except the `SyntheticMock*` file, plus the outputs derived from the data (`data/processed/*.npz` and everything under `results/`), but check `git status` before every commit, and never force-add (`git add -f`) a data file.

---

## 📄 Manuscript

The complete text, including full empirical results, methodologies, figures, and references, is available in **[`main_text/Master's Dissertation Final.pdf`](https://github.com/mischasemenov/Masters-Dissertation-Project/blob/main/main_text/Master's%20Dissertation%20Final.pdf)**.

---

## 📬 Contact

If you have questions regarding the methodology or execution, feel free to reach out:

* **Author:** [Mikhail Semenov]
* **Email:** [ms624@st-andrews.ac.uk]
