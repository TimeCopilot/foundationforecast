# Foundation Model Hub

**foundationforecast** provides a unified API for state-of-the-art foundation models for time series forecasting. Run multiple pretrained models through [`FoundationForecast`](api/forecaster.md) with minimal code changes.

!!! tip "Reusing loaded weights"
    By default, models cache loaded weights across repeated forecasts. See [Model Weight Cache](model-weight-cache.md) for `reuse_loaded_model`, `set_max_cached_models()`, and `clean_cache`.

!!! note "Family example notebooks"
    Example notebooks for foundation model families are in [Examples](examples/index.md#foundation-models). CIProto: [ci-proto-family.ipynb](examples/ci-proto-family.ipynb) (requires `foundationforecast[ci-proto]`).

!!! tip "Forecast multiple models using a unified API"

    ```python
    import pandas as pd
    from foundationforecast import FoundationForecast
    from foundationforecast.models import Chronos, Toto

    df = pd.read_csv(
        "https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv",
        parse_dates=["ds"],
    )
    ff = FoundationForecast(
        models=[
            Chronos(),
            Toto(context_length=256),
        ]
    )

    fcst_df = ff.forecast(df=df, h=12, freq="MS")
    cv_df = ff.cross_validation(df=df, h=12, freq="MS")
    ```

---

## Foundation Models

Below is the list of available foundation models. Click a model name for API details.

- [ChakraTS](api/models/foundation/models.md#foundationforecast.models.chakrats.ChakraTS) ([yhatlabs.com/models](https://yhatlabs.com/models)) — hosted; requires `YHAT_API_KEY`
- [ChakraTS-OS](api/models/foundation/models.md#foundationforecast.models.chakrats_os.ChakraTSOS) ([ChakraTS-OS-10M](https://huggingface.co/yhatlabs/ChakraTS-OS-10M); requires `yhatmodels>=0.1.3`) — 21 native quantiles (0.01–0.99), known-future `X_df`; [non-commercial weights](https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md), licence accepted in code (`license_accepted=True`) or once with a yhatlabs.com account (`YHAT_MODELS_TOKEN`)
- [Chronos](api/models/foundation/models.md#foundationforecast.models.chronos.Chronos) ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)) — Chronos-3 (`amazon/chronos-3-{tiny,mini,small,base,large}`, [blog](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language)): 103 native quantiles (0.001–0.999), known-future `X_df`, no finetuning; `cross_learning=True` shares information across the series in a batch (default False, so each series is forecast on its own)
- [CIProto](api/models/foundation/models.md#foundationforecast.models.ciproto.CIProto) ([ci-proto](https://huggingface.co/ContinuousIntelligence/ci-proto); requires `foundationforecast[ci-proto]` / `continuousintelligence>=0.1.1`) — native quantiles 0.1–0.9, known-future `X_df`, very long context; [ci-proto Code and Model Licence](https://github.com/continuousintelligence/ci/blob/main/LICENCE). Uses ci-proto, released by Continuous Intelligence. Continuous Intelligence does not endorse or approve this product or service.
- [FlowState](api/models/foundation/models.md#foundationforecast.models.flowstate.FlowState) ([arXiv:2508.05287](https://arxiv.org/abs/2508.05287)) — Python 3.11–3.13
- [Kumo](api/models/foundation/models.md#foundationforecast.models.kumo.Kumo) ([Kumo-TS](https://github.com/NVIDIA/Kumo-TS), [`nvidia/Kumo-Forecast`](https://huggingface.co/nvidia/Kumo-Forecast); requires `timecopilot-kumo-forecast>=0.1.0`) — point forecasts only (intervals need `prediction_intervals`); 512-step context, 72-step native horizon with autoregressive rollout; Apache-2.0
- [Moirai](api/models/foundation/models.md#foundationforecast.models.moirai.Moirai) ([arXiv:2402.02592](https://arxiv.org/abs/2402.02592))
- [PatchTST-FM](api/models/foundation/models.md#foundationforecast.models.patchtst_fm.PatchTSTFM) ([arXiv:2602.06909](https://arxiv.org/abs/2602.06909)) — Python 3.11–3.13; [`ibm-research/patchtst-fm-r1`](https://huggingface.co/ibm-research/patchtst-fm-r1), [`ibm-granite/granite-timeseries-patchtst-fm-r1`](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r1) (CC-BY-NC-SA-4.0), and [`ibm-granite/granite-timeseries-patchtst-fm-r2`](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2) (Apache-2.0 / OpenMDW 1.0; requires `granite-tsfm>=0.3.9`)
- [Simons](api/models/foundation/models.md#foundationforecast.models.simons.Simons) ([Simons-25M/60M/178M/297M](https://huggingface.co/collections/abel-lab/simons-1-6ae3d4ce9705938e293c52dd); requires `simons-forecasting>=0.1.3`) — 9 native quantiles (0.1–0.9), known-future `X_df`; weights [OpenMDW-1.1](https://huggingface.co/abel-lab/Simons-297M/blob/main/LICENSE)
- [Sundial](api/models/foundation/models.md#foundationforecast.models.sundial.Sundial) ([arXiv:2502.00816](https://arxiv.org/pdf/2502.00816))
- [T0](api/models/foundation/models.md#foundationforecast.models.t0.T0) ([t0-alpha](https://huggingface.co/theforecastingcompany/t0-alpha), [t0-beta](https://huggingface.co/theforecastingcompany/t0-beta), [t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma); requires `tfc-t0[torch]>=0.6.0`) — Python 3.11–3.13
- [Tabby](api/models/foundation/models.md#foundationforecast.models.tabby.Tabby) ([arXiv:2609.13956](https://arxiv.org/abs/2609.13956), [`paris-noah/Tabby`](https://huggingface.co/paris-noah/Tabby)) — 99 native quantiles (0.01–0.99); `trust_remote_code`; [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- [TabPFN](api/models/foundation/models.md#foundationforecast.models.tabpfn.TabPFN) ([arXiv:2501.02945](https://arxiv.org/abs/2501.02945)) — Python 3.10–3.12; TabPFN-2 (default) and TabPFN-3 via `model_path`; TabPFN-3 is LOCAL-only; weights use the [TabPFN NC license](https://ux.priorlabs.ai) (`TABPFN_TOKEN`)
- [Tafsut](api/models/foundation/models.md#foundationforecast.models.tafsut.Tafsut) ([GitHub](https://github.com/Tafsut-FM/tafsut))
- [TiRex / TiRex-2](api/models/foundation/models.md#foundationforecast.models.tirex.TiRex) ([arXiv:2505.23719](https://arxiv.org/abs/2505.23719), [arXiv:2607.01204](https://arxiv.org/abs/2607.01204)) — Python 3.11+
- [TimeH2O](api/models/foundation/models.md#foundationforecast.models.timeh2o.TimeH2O) ([timeh2o-v1](https://huggingface.co/h2oai/timeh2o-v1), [timeh2o-v1-tiny](https://huggingface.co/h2oai/timeh2o-v1-tiny); requires `h2ofm>=0.43.0`) — Python 3.12+; gated, non-commercial weights (`HF_TOKEN`)
- [TimeGPT](api/models/foundation/models.md#foundationforecast.models.timegpt.TimeGPT) ([arXiv:2310.03589](https://arxiv.org/abs/2310.03589)) — requires `NIXTLA_API_KEY`
- [TimesFM](api/models/foundation/models.md#foundationforecast.models.timesfm.TimesFM) ([arXiv:2310.10688](https://arxiv.org/abs/2310.10688)) — supports 1.0, 2.0, 2.5, and 3.0; 3.0 weights are [non-commercial](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)
- [Timestral](api/models/foundation/models.md#foundationforecast.models.timestral.Timestral) ([Timestral-5M/28M/123M/209M](https://huggingface.co/collections/mistralai/timestral); requires `timecopilot-timestral>=0.1.0`) — Modified MIT weights (revenue cap)
- [Toto](api/models/foundation/models.md#foundationforecast.models.toto.Toto) ([arXiv:2505.14766](https://arxiv.org/abs/2505.14766))
