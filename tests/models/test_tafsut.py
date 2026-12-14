from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pandas as pd
import pytest
import torch
from tafsut import TafsutModel

from foundationforecast import FoundationForecast
from foundationforecast.models.tafsut import Tafsut


@pytest.fixture
def panel():
    end = pd.Timestamp("2026-01-05")
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": pd.date_range(end=end, periods=len(history), freq="D"),
                    "y": history,
                    "promo": np.asarray(history) + 10,
                    "past_only": np.asarray(history) + 20,
                }
            )
            for uid, history in [("c", [6, 7]), ("a", [1, 2]), ("b", [2, 3, 4, 5])]
        ],
        ignore_index=True,
    )
    X_df = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b", "c", "c"],
            "ds": list(pd.date_range("2026-01-06", periods=2, freq="D")) * 3,
            "promo": [1, 2, 3, 4, 5, 6],
            "past_only": np.nan,
        }
    )
    # Exercise sorting and timestamp normalization through the public API.
    X_df["ds"] = X_df["ds"].astype(str)
    return df.iloc[::-1], X_df.iloc[::-1]


@pytest.fixture
def backend(monkeypatch):
    cfg = SimpleNamespace(quantiles=[q / 10 for q in range(1, 10)])
    backbone_loader = Mock(return_value=Mock(cfg=cfg))
    adapter = Mock(cfg=cfg)
    adapter.eval.return_value = adapter
    adapter_loader = Mock(return_value=adapter)

    def predict(model, context, horizon, *, future_covariates=None, **kwargs):
        median = (
            np.zeros((len(context), horizon), dtype=np.float32)
            if future_covariates is None
            else future_covariates[:, 0]
        )
        return torch.as_tensor(median[..., None] + np.arange(-4, 5))

    forecast = Mock(side_effect=predict)
    monkeypatch.setattr(
        "foundationforecast.models.tafsut.TafsutModel.from_pretrained", backbone_loader
    )
    monkeypatch.setattr(
        "foundationforecast.models.tafsut.TafsutAdapter.from_pretrained", adapter_loader
    )
    monkeypatch.setattr("foundationforecast.models.tafsut.tafsut_forecast", forecast)
    return backbone_loader, adapter_loader, forecast


def test_default_checkpoints():
    model = Tafsut()

    assert model.repo_id == "Tafsut-FM/tafsut-fev"
    assert model.adapter_repo_id == "Tafsut-FM/tafsut-adapter"


def test_forecast_with_adapter_aligns_batches(panel, backend):
    df, X_df = panel
    backbone_loader, adapter_loader, forecast = backend
    model = Tafsut(
        context_length=3,
        batch_size=2,
        reuse_loaded_model=False,
    )
    ff = FoundationForecast(models=[model])

    result = ff.forecast(df, h=2, freq="D", X_df=X_df, quantiles=[0.25, 0.5])

    assert result["unique_id"].tolist() == ["a", "a", "b", "b", "c", "c"]
    np.testing.assert_array_equal(result["Tafsut"], [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(result["Tafsut-q-25"], result["Tafsut"] - 2.5)
    np.testing.assert_array_equal(result["Tafsut-q-50"], result["Tafsut"])

    backbone_loader.assert_called_once_with(model.repo_id, device=model.device)
    adapter_loader.assert_called_once_with(model.adapter_repo_id, device=model.device)
    first, last = forecast.call_args_list
    np.testing.assert_array_equal(first.args[1], [[np.nan, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(
        first.kwargs["past_covariates"],
        [
            [[np.nan, 11, 12], [np.nan, 21, 22]],
            [[13, 14, 15], [23, 24, 25]],
        ],
    )
    np.testing.assert_array_equal(
        first.kwargs["future_covariates"],
        [[[1, 2], [np.nan, np.nan]], [[3, 4], [np.nan, np.nan]]],
    )
    np.testing.assert_array_equal(last.args[1], [[6, 7]])
    np.testing.assert_array_equal(last.kwargs["future_covariates"][0, 0], [5, 6])


def test_adapter_uses_callable_prior_for_legacy_checkpoint(panel, backend):
    df, X_df = panel
    backbone_loader, adapter_loader, forecast = backend
    cfg = SimpleNamespace(quantiles=[q / 10 for q in range(1, 10)])
    legacy = Mock(spec=TafsutModel, cfg=cfg)
    backbone_loader.return_value = legacy
    predict = forecast.side_effect
    model = Tafsut(repo_id="local-legacy-checkpoint", reuse_loaded_model=False)

    def predict_with_legacy_prior(source, context, horizon, **kwargs):
        if source is legacy:
            assert torch.equal(kwargs["context_mask"], context.isfinite())
        else:
            assert kwargs["quantile_levels"] == cfg.quantiles
            targets = torch.as_tensor(context)
            prior = source(targets, targets.isfinite(), horizon)
            assert prior.shape == (len(targets), horizon, len(cfg.quantiles))
        return predict(source, context, horizon, **kwargs)

    forecast.side_effect = predict_with_legacy_prior
    result = FoundationForecast(models=[model]).forecast(df, h=2, freq="D", X_df=X_df)

    np.testing.assert_array_equal(result["Tafsut"], [1, 2, 3, 4, 5, 6])
    backbone_loader.assert_called_once_with(model.repo_id, device=model.device)
    adapter_loader.assert_called_once_with(model.adapter_repo_id, device=model.device)


def test_adapter_is_optional_and_respects_exog_strategy(panel, backend):
    df, X_df = panel
    backbone_loader, adapter_loader, forecast = backend
    model = Tafsut(reuse_loaded_model=False)
    disabled = Tafsut(exog_strategy=False, reuse_loaded_model=False)
    expected = model.forecast(df, h=2, freq="D", level=[80])
    result = disabled.forecast(df, h=2, freq="D", level=[80], X_df=X_df)

    pd.testing.assert_frame_equal(result, expected)
    adapter_loader.assert_not_called()
    assert (
        backbone_loader.call_args_list == [call(model.repo_id, device=model.device)] * 2
    )
    assert all(
        "adapter" not in invocation.kwargs for invocation in forecast.call_args_list
    )

    with pytest.raises(ValueError, match="does not support known-future"):
        Tafsut(adapter_repo_id=None).forecast(df, h=2, freq="D", X_df=X_df)


def test_adapter_rejects_misaligned_future_timestamps(panel, backend):
    df, X_df = panel
    X_df = X_df.assign(ds=pd.to_datetime(X_df["ds"]) + pd.Timedelta(days=1))
    model = Tafsut(adapter_repo_id="local-adapter")

    with pytest.raises(ValueError, match="timestamps must match the forecast grid"):
        model.forecast(df, h=2, freq="D", X_df=X_df)

    backend[0].assert_not_called()
    backend[1].assert_not_called()


def test_adapter_cache_distinguishes_checkpoints(panel, backend):
    df, X_df = panel
    _, adapter_loader, _ = backend
    model_a = Tafsut(repo_id="test-backbone", adapter_repo_id="adapter-a")
    model_b = Tafsut(repo_id="test-backbone", adapter_repo_id="adapter-b")

    try:
        for model in (model_a, model_a, model_b, model_b):
            model.forecast(df, h=2, freq="D", X_df=X_df)
        model_b.clear_model_cache()
        model_b.forecast(df, h=2, freq="D", X_df=X_df)
    finally:
        model_b.clear_model_cache()

    assert [entry.args[0] for entry in adapter_loader.call_args_list] == [
        "adapter-a",
        "adapter-b",
        "adapter-b",
    ]
