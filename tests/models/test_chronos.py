import pandas as pd
import pytest
import torch
from chronos import Chronos3Pipeline

from tests.helpers import generate_panel_with_futr_exog, generate_series
from foundationforecast.models.chronos import (
    Chronos,
    ChronosFinetuningConfig,
    _is_daily_or_coarser,
    _QuantileBatchPredictor,
)

pytestmark = pytest.mark.models

CHRONOS_3 = "amazon/chronos-3-tiny"


def test_chronos_default_dtype_is_float32():
    """Ensure Chronos defaults to float32 dtype."""
    model = Chronos(repo_id="amazon/chronos-t5-tiny")
    assert model.dtype == torch.float32


def test_chronos_forecast_with_bfloat16():
    """Ensure Chronos runs a real forecast with a custom dtype."""
    model = Chronos(
        repo_id="amazon/chronos-bolt-tiny",
        dtype=torch.bfloat16,
        alias="Chronos-Bolt",
    )
    df = generate_series(n_series=1, freq="D", min_length=20, max_length=20)
    fcst = model.forecast(df=df, h=2, freq="D")
    assert fcst.shape == (2, 3)
    assert "Chronos-Bolt" in fcst.columns


def test_chronos_finetuning_save_and_reuse(tmp_path):
    """Finetune with save_path, run cross-validation,
    then forecast using the saved path."""
    save_path = tmp_path / "chronos2-finetuned"
    config = ChronosFinetuningConfig(
        finetune_steps=2,
        save_path=save_path,
    )
    model = Chronos(
        repo_id="autogluon/chronos-2-small",
        finetuning_config=config,
        batch_size=2,
    )
    n_series = 2
    df = generate_series(n_series, freq="MS")

    cv_df = model.cross_validation(df, h=2, n_windows=1, freq="MS")
    assert not cv_df.empty
    assert "Chronos" in cv_df.columns

    assert save_path.is_dir(), f"Finetuned model should be saved to {save_path}"
    assert (save_path / "config.json").exists(), "Expected config.json "

    model_reuse = Chronos(
        repo_id=str(save_path),
        finetuning_config=None,
        batch_size=2,
    )
    fcst = model_reuse.forecast(df, h=2, freq="MS")
    assert not fcst.empty
    assert "Chronos" in fcst.columns
    assert len(fcst) == n_series * 2  # h=2 per series


def test_chronos_lora_finetuning_save_and_reuse(tmp_path):
    """Finetune Chronos-2 with LoRA and save_path, then load from path and forecast."""
    save_path = tmp_path / "chronos2-lora-finetuned"
    config = ChronosFinetuningConfig(
        finetune_steps=2,
        finetune_mode="lora",
        learning_rate=1e-5,
        save_path=save_path,
    )
    model = Chronos(
        repo_id="autogluon/chronos-2-small",
        finetuning_config=config,
        batch_size=2,
    )
    n_series = 2
    df = generate_series(n_series, freq="MS")

    fcst = model.forecast(df, h=2, freq="MS")
    assert not fcst.empty
    assert "Chronos" in fcst.columns

    assert save_path.is_dir(), f"LoRA checkpoint should be saved to {save_path}"
    assert (save_path / "adapter_config.json").exists(), "Expected adapter_config.json "

    model_reuse = Chronos(
        repo_id=str(save_path),
        finetuning_config=None,
        batch_size=2,
    )
    fcst_reuse = model_reuse.forecast(df, h=2, freq="MS")
    assert not fcst_reuse.empty
    assert "Chronos" in fcst_reuse.columns
    assert len(fcst_reuse) == n_series * 2


class _FakeOOMPipeline:
    """Raises CUDA OOM while ``batch_size`` is above ``fits_at``."""

    def __init__(self, fits_at: int | None = None, fail_times: int = 0) -> None:
        self.fits_at = fits_at
        self.fail_times = fail_times
        self.calls: list[dict] = []

    def predict_quantiles(self, batch, **kwargs):
        self.calls.append(kwargs)
        if self.fits_at is not None and kwargs.get("batch_size", 0) > self.fits_at:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        if self.fail_times > 0:
            self.fail_times -= 1
            raise torch.cuda.OutOfMemoryError("fake OOM")
        return ("quantiles", "mean", batch)


def _oom_predictor(
    model, *, batch_size: int, adaptive: bool, pass_batch_size: bool | None = None
):
    return _QuantileBatchPredictor(
        model,
        prediction_length=3,
        quantile_levels=[0.1, 0.5, 0.9],
        batch_size=batch_size,
        pass_batch_size=adaptive if pass_batch_size is None else pass_batch_size,
        adaptive_batch_size=adaptive,
    )


def test_oom_backoff_halves_batch_size_until_it_fits_and_keeps_it():
    model = _FakeOOMPipeline(fits_at=4)
    predict = _oom_predictor(model, batch_size=16, adaptive=True)

    assert predict("b0") == ("quantiles", "mean", "b0")
    assert [c["batch_size"] for c in model.calls] == [16, 8, 4]
    assert predict.batch_size == 4

    # Later batches start from the reduced size without retrying.
    assert predict("b1") == ("quantiles", "mean", "b1")
    assert model.calls[-1]["batch_size"] == 4
    assert len(model.calls) == 4


def test_oom_backoff_passes_prediction_kwargs():
    model = _FakeOOMPipeline()
    predict = _oom_predictor(model, batch_size=8, adaptive=True)
    predict("b0")
    assert model.calls == [
        {"prediction_length": 3, "quantile_levels": [0.1, 0.5, 0.9], "batch_size": 8}
    ]


def test_oom_backoff_reraises_when_batch_size_cannot_be_halved():
    model = _FakeOOMPipeline(fits_at=0)
    predict = _oom_predictor(model, batch_size=2, adaptive=True)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        predict("b0")
    # 2 → 1, then OOM at 1 is fatal.
    assert [c["batch_size"] for c in model.calls] == [2, 1]
    assert predict.batch_size == 1


def test_oom_backoff_non_adaptive_pipeline_reraises_without_batch_size():
    model = _FakeOOMPipeline(fail_times=1)
    predict = _oom_predictor(model, batch_size=16, adaptive=False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        predict("b0")
    assert len(model.calls) == 1
    assert "batch_size" not in model.calls[0]
    assert predict.batch_size == 16


def test_oom_without_backoff_forwards_batch_size_and_reraises():
    model = _FakeOOMPipeline(fail_times=1)
    predict = _oom_predictor(model, batch_size=16, adaptive=False, pass_batch_size=True)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        predict("b0")
    assert [c["batch_size"] for c in model.calls] == [16]
    assert predict.batch_size == 16


@pytest.mark.parametrize(
    ("freq", "expected"),
    [
        ("30min", False),
        ("h", False),
        ("D", True),
        ("B", True),
        ("W", True),
        ("MS", True),
    ],
)
def test_is_daily_or_coarser(freq, expected):
    assert _is_daily_or_coarser(freq) is expected


@pytest.mark.parametrize("cross_learning", [False, True])
@pytest.mark.parametrize(("freq", "trend"), [("h", False), ("D", True)])
def test_chronos3_predict_kwargs(cross_learning, freq, trend):
    model = Chronos(repo_id=CHRONOS_3, cross_learning=cross_learning)
    pipeline = Chronos3Pipeline.__new__(Chronos3Pipeline)
    assert model._predict_kwargs(pipeline, freq) == {
        "cross_learning": cross_learning,
        "trend_differencing": trend,
    }


def test_chronos_bolt_gets_no_grouped_predict_kwargs():
    model = Chronos(repo_id="amazon/chronos-bolt-tiny", cross_learning=True)
    with model._get_model() as pipeline:
        assert model._predict_kwargs(pipeline, "D") == {}


def test_chronos3_supports_native_futr_exog():
    assert Chronos(repo_id=CHRONOS_3).supports_native_futr_exog()
    assert not Chronos(repo_id="amazon/chronos-bolt-tiny").supports_native_futr_exog()


def test_chronos3_cross_learning_off_keeps_series_independent():
    df = generate_series(n_series=4, freq="D", min_length=60, max_length=60)
    model = Chronos(repo_id=CHRONOS_3, alias="Chronos-3", batch_size=4)
    panel = model.forecast(df, h=7, freq="D")
    alone = model.forecast(df[df["unique_id"] == "0"], h=7, freq="D")
    pd.testing.assert_series_equal(
        panel.loc[panel["unique_id"] == "0", "Chronos-3"].reset_index(drop=True),
        alone["Chronos-3"].reset_index(drop=True),
        atol=1e-5,
    )


def test_chronos3_cross_learning_reaches_the_pipeline():
    df = generate_series(n_series=4, freq="D", min_length=60, max_length=60)
    off = Chronos(repo_id=CHRONOS_3, alias="m", batch_size=4).forecast(df, h=7)
    on = Chronos(
        repo_id=CHRONOS_3, alias="m", batch_size=4, cross_learning=True
    ).forecast(df, h=7)
    assert not off["m"].equals(on["m"])


def test_chronos3_native_levels_beyond_0_1_and_0_9():
    df = generate_series(n_series=2, freq="D", min_length=60, max_length=60)
    # Chronos-3 clips forecasts of non-negative series at 0, which ties the tails.
    df["y"] -= 10
    fcst = Chronos(repo_id=CHRONOS_3, alias="m").forecast(df, h=7, level=[80, 98])
    assert (fcst["m-lo-98"] < fcst["m-lo-80"]).all()
    assert (fcst["m-hi-98"] > fcst["m-hi-80"]).all()


def test_chronos3_forecasts_with_futr_exog():
    df, X_df, _ = generate_panel_with_futr_exog(
        2, freq="D", h=5, min_length=60, max_length=60
    )
    fcst = Chronos(repo_id=CHRONOS_3, alias="m").forecast(
        df, h=5, X_df=X_df, level=[90]
    )
    assert len(fcst) == 10
    assert fcst[["m", "m-lo-90", "m-hi-90"]].notna().all().all()


def test_chronos3_finetuning_raises():
    df = generate_series(n_series=1, freq="D", min_length=40, max_length=40)
    model = Chronos(
        repo_id=CHRONOS_3,
        finetuning_config=ChronosFinetuningConfig(finetune_steps=1),
    )
    with pytest.raises(ValueError, match="Chronos-3"):
        model.forecast(df, h=3)


class _RecordingChronos3(Chronos3Pipeline):
    """Chronos-3 stand-in that records ``predict`` kwargs; no weights needed."""

    quantiles = [0.1, 0.5, 0.9]

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, inputs, prediction_length=None, **kwargs):
        self.calls.append(kwargs)
        return [torch.zeros(1, 3, prediction_length) for _ in range(len(inputs))]


def test_chronos3_point_forecast_uses_configured_batch_size():
    pipeline = _RecordingChronos3()
    model = Chronos(repo_id=CHRONOS_3, batch_size=256, cross_learning=True)
    batches = [torch.zeros(4, 10), torch.zeros(2, 10)]
    mean, quantiles = model._predict(
        pipeline,
        batches,  # type: ignore[arg-type]
        h=3,
        quantiles=None,
        freq="h",
    )
    assert mean.shape == (6, 3)
    assert quantiles is None
    assert [c["batch_size"] for c in pipeline.calls] == [256, 256]
    assert all(c["cross_learning"] is True for c in pipeline.calls)


class _OOMChronos3(_RecordingChronos3):
    """Chronos-3 stand-in whose ``predict_quantiles`` always runs out of memory."""

    def predict_quantiles(self, inputs, **kwargs):
        self.calls.append(kwargs)
        raise torch.cuda.OutOfMemoryError("fake OOM")


@pytest.mark.parametrize(
    ("cross_learning", "expected_batch_sizes"),
    [(True, [256]), (False, [256, 128, 64, 32, 16, 8, 4, 2, 1])],
)
def test_chronos3_oom_backoff_only_without_cross_learning(
    cross_learning, expected_batch_sizes
):
    pipeline = _OOMChronos3()
    model = Chronos(repo_id=CHRONOS_3, batch_size=256, cross_learning=cross_learning)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        model._predict(
            pipeline,
            [torch.zeros(4, 10)],  # type: ignore[arg-type]
            h=3,
            quantiles=[0.1, 0.5, 0.9],
            freq="h",
        )
    assert [c["batch_size"] for c in pipeline.calls] == expected_batch_sizes
