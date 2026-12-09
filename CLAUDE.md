# Project: volsurf (built on my MSc dissertation code)

## What this is
GP surfaces for SPX implied volatility. Point-estimated GP (sklearn, L-BFGS-B)
vs Bayesian GP (NumPyro NUTS). Thesis PDF: main_text/Master's Dissertation Final.pdf
Code: bayesian-gp-volatility-surface/

## Conventions
- Target is total variance w = sigma_imp^2 * T
- Log-moneyness k = log(K / S0); T in years
- Inputs and GP residuals (w - prior) are standardised with StandardScaler before fitting
- Calendar arbitrage: dw/dT >= 0. Butterfly arbitrage: d2C/dK2 >= 0 (via Black-Scholes call prices)

## Rules
- The tag thesis-v1 is the code behind the published thesis results. Never rewrite history.
- No behaviour change without a test (pytest).
- Explain every change before making it; keep diffs small.
- Real CBOE data is proprietary and must never be committed. Only mock/synthetic data in data/.