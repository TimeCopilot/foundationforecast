# Examples

Interactive notebooks for common **foundationforecast** workflows. Pick a section below based on your goal, or browse the sidebar.

For model API details, see the [Model Hub](../model-hub.md).

## Core Workflows

| Notebook | What you'll learn | Prerequisites |
|----------|-------------------|---------------|
| [Forecaster Quickstart](forecaster-quickstart.ipynb) | Forecast and cross-validate with `FoundationForecast` and foundation models | Python 3.10+ |
| [Anomaly Detection](anomaly-detection-forecaster-quickstart.ipynb) | Detect anomalies with Chronos and FlowState | Python 3.11+ for FlowState |
| [Compare Foundation Models](ts-foundation-models-comparison-quickstart.ipynb) | Benchmark multiple foundation models side by side | Python 3.10+; GPU optional |
| [Exogenous variables](exogenous-variables.ipynb) | Panel forecast with `X_df`, native exog, and `exog_strategy=False` for mixed models | Python 3.10+; GPU recommended for Chronos-2 |
| [Conformal prediction](conformal-prediction.ipynb) | CV-calibrated intervals with `prediction_intervals` on M4 Hourly | Python 3.10+; GPU optional |
| [Conformal under distribution shift](conformal-distribution-shift.ipynb) | Chronos intervals, pooled split conformal and `PID` on GOOGL daily prices with changing volatility | Python 3.10+; GPU optional |
| [Adaptive conformal replay](conformal-aci.ipynb) | Plot a finite ACI forecast, then compare held-out coverage, width and non-finite intervals with static conformal and PID on M4 Hourly | Python 3.10+; GPU optional |
| [Prophet adapter](prophet-adapter.ipynb) | Swap `Prophet()` for `FoundationProphet(model=...)`, in-sample backtests, regressors and Prophet diagnostics | Python 3.10+; `foundationforecast[prophet]` |

## Foundation Models

| Notebook | What you'll learn | Prerequisites |
|----------|-------------------|---------------|
| [Chronos Family](chronos-family.ipynb) | Forecast with Chronos 1.x and 2.x checkpoints | Python 3.10+ |
| [CIProto](ci-proto-family.ipynb) | Forecast with Continuous Intelligence ci-proto (native quantiles, optional `ci-proto` extra) | Python 3.10+; `foundationforecast[ci-proto]`; GPU recommended |
| [TimesFM Family](timesfm-family.ipynb) | Forecast with TimesFM 1.0, 2.0, 2.5, and 3.0 with prediction intervals | Python 3.10+ |
| [TiRex Family](tirex-family.ipynb) | Forecast with TiRex 1.0 and 2.0 | Python 3.11+ |
| [Tabby Family](tabby-family.ipynb) | Cross-validate Tabby (`paris-noah/Tabby`) with its published GIFT-Eval inference settings | Python 3.10+ |
| [Kumo Family](kumo-family.ipynb) | Forecast with NVIDIA Kumo-Forecast (point forecasts) and add conformal intervals | Python 3.10+; GPU recommended |
| [TabPFN Family](tabpfn-family.ipynb) | Forecast with TabPFN-2 and TabPFN-3 (LOCAL) | Python 3.10–3.12; `TABPFN_TOKEN` |
| [Toto Family](toto-family.ipynb) | Forecast with Toto 1.0 and 2.0 | Python 3.10+ |
| [PatchTST-FM Family](patchtst-fm-family.ipynb) | Forecast with IBM Research and Granite PatchTST-FM r1/r2 | Python 3.11–3.13; GPU recommended |
| [Simons Family](simons-family.ipynb) | Forecast with Simons 25M, 60M, 178M and 297M | Python 3.10+ |
| [Timestral Family](timestral-family.ipynb) | Forecast with Timestral 5M, 28M, 123M and 209M | Python 3.10+ |
| [T0 Family](t0-family.ipynb) | Forecast with t0-alpha, t0-beta and t0-gamma, including the t0-gamma benchmark settings | Python 3.11–3.13 |
| [TimeH2O Family](timeh2o-family.ipynb) | Forecast with timeh2o-v1 and timeh2o-v1-tiny, including benchmark settings and known-future covariates | Python 3.12+; gated (`HF_TOKEN`) |
| [ChakraTS Family](chakrats-family.ipynb) | Forecast with ChakraTS-OS-10M (pro and fast presets) and known-future covariates | Python 3.10+; non-commercial license (`license_accepted=True`) |
| [Finetuning](finetuning.ipynb) | Adapt Chronos 2 and TimeGPT to your data | Python 3.10+; GPU recommended |
