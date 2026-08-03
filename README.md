# USD/IDR Exchange Rate Forecasting — Kernel Regression vs ARIMA Stress Test

> An adversarial benchmark of non-parametric **Nadaraya-Watson kernel regression** (6,200-combination GCV grid search) against **ARIMA/ARIMA-GARCH** on the USD/IDR exchange rate — with an honest chronological hold-out that exposes kernel overfitting.

![Model comparison](figures/02_model_comparison_stress_test.png)

## Problem

Exchange-rate practitioners face a recurring modeling choice: flexible non-parametric estimators fit historical data beautifully, but do they actually *forecast* better than a disciplined parametric model? This project stress-tests both families on USD/IDR under strict out-of-sample rules — chronological split, transform parameters estimated on train only, all metrics computed on the original Rupiah scale — so neither side can win by leaking information.

## Data

- **Source:** Yahoo Finance, ticker `IDR=X` (USD/IDR daily), fetched via `yfinance`
- **Size:** 518 daily observations over 2 years (mean Rp16,315, range Rp15,069–17,052 in-sample)
- **Split:** chronological **90% train (467) / 10% test (51)** with absolute isolation

## Approach

Two preprocessing tracks feed four competing models (plus a naive random-walk benchmark):

| Track | Models |
|---|---|
| Raw series | Kernel Raw (Nadaraya-Watson) |
| Box-Cox (λ = 13.58, train-estimated) + differencing (d = 1 by ADF) | ARIMA, ARIMA-GARCH, Kernel BC |

1. **ARIMA:** ACF/PACF candidate identification → 9 combinations → **ARIMA(0,1,1)** by minimum AIC; Ljung-Box confirms white noise; ARCH-LM significant → **GARCH(1,1)-t** layered on top
2. **Kernel regression:** grid over **31 lag subsets × 50 bandwidths × 4 kernels** (Epanechnikov, Gaussian, biweight, tricube) = 6,200 combinations per track, selected by leave-one-out **GCV** (vectorized + parallel) → tricube kernel, lag-1, h = 0.123 (raw) / 0.246 (Box-Cox)
3. **Evaluation:** MAE, RMSE, sMAPE after inverse transform; **Diebold-Mariano test** for statistical significance of accuracy differences

## Results

| Model | MAE (Rp) | RMSE (Rp) | sMAPE |
|---|---|---|---|
| Naive (random walk) | 540 | 638 | 3.12% |
| **ARIMA(0,1,1)** | **504** | **600** | **2.91%** |
| ARIMA-GARCH | 504 | 600 | 2.91% |
| Kernel Raw (tricube, lag-1) | 763 | 845 | 4.45% |
| Kernel Box-Cox | 592 | 698 | 3.43% |

- **ARIMA wins out-of-sample**, and the Diebold-Mariano test confirms its edge over both kernel variants and the naive benchmark is statistically significant (p < 0.001); GARCH adds volatility bands but identical point forecasts
- The kernel model fit the training data far better (in-sample R² = 91.4% raw) — a textbook **overfitting** case caught only because validation was honestly chronological
- Takeaway: for near-random-walk financial series, flexible smoothers memorize noise; a parsimonious ARIMA generalizes better

![Test period forecasts](figures/03_test_period_forecasts.png)

## Repository Structure

```
├── notebooks/usdidr_kernel_vs_arima.ipynb   # full pipeline, executed with outputs
└── figures/                                 # exported charts
```

## Reproducing

```bash
pip install numpy pandas matplotlib scipy statsmodels arch joblib yfinance
jupyter notebook notebooks/usdidr_kernel_vs_arima.ipynb
```
Data is downloaded automatically from Yahoo Finance at run time.

## Author

**Wong Ryan Sebastian** — Statistics, Diponegoro University
