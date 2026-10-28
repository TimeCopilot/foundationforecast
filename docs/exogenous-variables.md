# Exogenous variables (known-future covariates)

**Exogenous variables (exog)** are **covariates**: extra inputs known over the forecast
horizon. Iteration 1 supports **future-known dynamic** covariates only.

## Data API

- **`df`**: `unique_id`, `ds`, `y`, plus exog columns. For **history**, exog must cover
  the observed period. For **`cross_validation()`** and **`detect_anomalies()`**, also
  include exog (and `y`) through the end of each fold so horizon covariates are read
  from `df`.
- **`X_df`**: `unique_id`, `ds`, exog columns (no `y`).
    - On **`forecast()`**: values for the **next `h` steps**.
    - On **`detect_anomalies()`**: optional alternative to exog columns in `df`, with a
      row for **every** `(unique_id, ds)` in `df` (extra rows are ignored). See
      [Anomaly detection](#anomaly-detection).
- Alias: **`futr_df`** = same as **`X_df`** on **`forecast()`**.
- **`futr_exog_list`** (optional): exog column names only (not `unique_id`, `ds`, or `y`).
  On **`forecast()`**, infer from `X_df` if omitted. On **`cross_validation()`**, infer
  from non-target columns in `df` if omitted. On **`detect_anomalies()`**, infer from
  `X_df` when passed, otherwise from non-target columns in `df`.

## Model constructor: `exog_strategy`

| Value | Behavior when horizon exog is provided |
|-------|----------------------------------------|
| `"auto"` (default) | Use **native** exog when the checkpoint supports it; otherwise **raise** |
| `False` | Ignore `X_df` / `futr_exog_list`; univariate forecast (also in CV and anomaly detection) |

When a model does not support native exog and you pass `X_df`, the library logs a
warning and raises `ValueError`. **`FoundationForecast`** checks every member model
before calling `forecast()`, `cross_validation()`, or `detect_anomalies()` so a
`fallback_model` is not used instead of that error. For mixed runs, set
`exog_strategy=False` on models that do not support native exog so they ignore horizon
exog.

## Native exog by checkpoint

FoundationForecast uses **`supports_native_futr_exog()`** on the forecaster instance
(usually a function of **`repo_id`** or API model id). Only these paths accept
`X_df` / CV exog under the default `"auto"` strategy.

| Wrapper | `repo_id` / id pattern | Native futr exog | Notes |
|---------|------------------------|------------------|-------|
| **ChakraTS-OS** | `yhatlabs/ChakraTS-OS-10M` | Yes | Numeric and categorical known-future covariates (`known` in `yhatmodels`) |
| **Chronos** | contains `chronos-2` or `chronos-3` (case-insensitive), e.g. `amazon/chronos-2`, `amazon/chronos-3-base` | Yes | Other Chronos checkpoints → error with `X_df` |
| **CIProto** | `ContinuousIntelligence/ci-proto` | Yes | Requires `foundationforecast[ci-proto]`; upstream `future_covariates` |
| **FlowState** | any | No | Use `exog_strategy=False` in multi-model runs |
| **Kumo** | any | No | Use `exog_strategy=False` in multi-model runs |
| **Moirai** | any | No | Use `exog_strategy=False` in multi-model runs |
| **PatchTST-FM** | any | No | Use `exog_strategy=False` in multi-model runs |
| **Simons** | `abel-lab/Simons-25M`, `Simons-60M`, `Simons-178M`, `Simons-297M` | Yes | Numeric known-future covariates; up to 16 usable columns |
| **Sundial** | any | No | Use `exog_strategy=False` in multi-model runs |
| **Tabby** | any | No | Use `exog_strategy=False` in multi-model runs |
| **TabPFN** | any | No | Use `exog_strategy=False` in multi-model runs |
| **T0** | `theforecastingcompany/t0-alpha`, `theforecastingcompany/t0-beta`, `theforecastingcompany/t0-gamma` | Yes | `future_covariates` in `tfc-t0` |
| **Tafsut** | any | No | Use `exog_strategy=False` in multi-model runs |
| **TiRex** | checkpoint `TiRex-2` or `TiRex-2-*`, e.g. `NX-AI/TiRex-2` | Yes | TiRex 1.0 (e.g. `NX-AI/TiRex`) → error with `X_df` |
| **TimeH2O** | `h2oai/timeh2o-v1` (any `repo_id` without `tiny`) | Yes | `future_covariates` in `h2ofm`; `h2oai/timeh2o-v1-tiny` → error with `X_df` |
| **TimeGPT** | any Nixtla `model=` id (e.g. `timegpt-1`, `timegpt-2`) | Yes | Hosted API via `X_df` |
| **TimesFM** | contains `3.0`, e.g. `google/timesfm-3.0-pytorch` | Yes | `1.0`, `2.0`, `2.5` → error with `X_df` |
| **Toto** | any | No | Use `exog_strategy=False` in multi-model runs |

Local checkpoint paths follow the same rules as Hugging Face `repo_id` strings passed to the
wrapper. For **`cross_validation()`**, pass exog in **`df`** through the holdout window; the
same native rules apply per checkpoint.

## Anomaly detection

`detect_anomalies()` runs in-sample cross-validation and flags values whose residual
falls outside the `level` interval, so covariate-aware models should see the same
covariates there as in `forecast()`. Every window is scored inside `df`, so covariates
must cover the whole history. Either:

- keep exog columns in **`df`**, exactly as for `cross_validation()`, or
- pass them separately in **`X_df`** with a row for every `(unique_id, ds)` in `df`.
  `X_df` is merged into `df` before the windows are built; a covariate cannot appear in
  both.

In mixed `FoundationForecast` runs, set `exog_strategy=False` on models without native
exog so they score anomalies univariately.

## Example

```python
import pandas as pd
from foundationforecast.models import Chronos, Tafsut
from foundationforecast import FoundationForecast

df = pd.read_parquet(
    "https://timecopilot.s3.amazonaws.com/public/data/electricity_price/train.parquet"
)
X_df = pd.read_parquet(
    "https://timecopilot.s3.amazonaws.com/public/data/electricity_price/futr_exog.parquet"
)
# Panel of fev-bench EPF markets (BE, DE, FR, NP, PJM); covariates unified as ex_1, ex_2

model = Chronos(repo_id="amazon/chronos-2", alias="Chronos-2")
fcst = model.forecast(df=df, h=24, X_df=X_df)

# Mixed FoundationForecast: native model + univariate models ignoring X_df
ff = FoundationForecast(
    models=[
        Chronos(repo_id="amazon/chronos-2", alias="Chronos-2"),
        Tafsut(alias="Tafsut", exog_strategy=False),
    ]
)
fcst_panel = ff.forecast(df=df, h=24, X_df=X_df)

# Cross-validation: exog columns in `df` through the holdout window (no X_df)
cv = model.cross_validation(df=df, h=24)

# Anomaly detection: exog columns in `df`, as in cross-validation
anomalies = ff.detect_anomalies(df=df, h=24, n_windows=2, level=99)

# ...or covariates kept apart in an X_df covering every (unique_id, ds) in df
exog_cols = ["ex_1", "ex_2"]
anomalies = model.detect_anomalies(
    df=df.drop(columns=exog_cols),
    h=24,
    n_windows=2,
    X_df=df[["unique_id", "ds", *exog_cols]],
)
```

See `docs/examples/exogenous-variables.ipynb` for more models.
