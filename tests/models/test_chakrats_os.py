from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from tests.helpers import generate_series
from foundationforecast.models.chakrats_os import ChakraTSOS

pytestmark = pytest.mark.models

LEVELS21 = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]


def _fake_forecast(
    values, h, quantiles="all", preset=None, known=None, cross_series=False
):
    """Each quantile column holds its own level, so mappings are checkable."""
    return [np.tile(np.asarray(LEVELS21, dtype=np.float32), (h, 1)) for _ in values]


def _mock_model(mocker, model: ChakraTSOS) -> MagicMock:
    backend = MagicMock()
    backend.forecast.side_effect = _fake_forecast
    backend.info = {"native_quantile_levels": LEVELS21}
    cm = MagicMock()
    cm.__enter__.return_value = backend
    cm.__exit__.return_value = None
    mocker.patch.object(model, "_get_model", return_value=cm)
    return backend


def test_native_quantiles_map_to_requested_levels(mocker):
    model = ChakraTSOS(batch_size=2)
    backend = _mock_model(mocker, model)
    df = generate_series(3, freq="D", min_length=32, max_length=32)
    fcst = model.forecast(df, h=4, freq="D", quantiles=[0.05, 0.25, 0.95])
    assert len(fcst) == 3 * 4
    assert np.allclose(fcst["ChakraTS-OS"], 0.5)
    for q in (5, 25, 95):
        assert np.allclose(fcst[f"ChakraTS-OS-q-{q}"], q / 100)
    assert backend.forecast.call_args.kwargs["quantiles"] == "all"
    assert "known" not in backend.forecast.call_args.kwargs


def test_native_futr_exog_passes_known_covariates(mocker):
    model = ChakraTSOS(batch_size=2, exog_strategy="auto")
    backend = _mock_model(mocker, model)
    n, h = 32, 3
    rng = np.random.default_rng(0)
    ds = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * n,
            "ds": ds,
            "y": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "cat": ["a", "b"] * (n // 2),
        }
    )
    futr_ds = pd.date_range(ds[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    X_df = pd.DataFrame(
        {
            "unique_id": ["A"] * h,
            "ds": futr_ds,
            "x1": rng.normal(size=h),
            "cat": ["a"] * h,
        }
    )

    fcst = model.forecast(df, h=h, freq="D", X_df=X_df)
    assert fcst.shape[0] == h
    assert fcst["ChakraTS-OS"].notna().all()
    known = backend.forecast.call_args.kwargs["known"]
    assert len(known) == 1 and set(known[0]) == {"x1", "cat"}
    assert len(known[0]["x1"]) == n + h and known[0]["x1"].dtype == np.float32
    assert (
        len(known[0]["cat"]) == n + h and known[0]["cat"].dtype == object
    )  # categories stay as labels


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_load_model_keeps_the_checkpoint_window(mocker, device):
    loaded = SimpleNamespace(
        presets={"fast": {"multi_scale": False}, "pro": {"multi_scale": True}}
    )
    mocked = mocker.patch(
        "foundationforecast.models.chakrats_os.YHatChakraTS.from_pretrained",
        return_value=loaded,
    )
    model = ChakraTSOS(repo_id="/tmp/chakrats-local")
    model.device = device
    assert model._load_model() is loaded
    mocked.assert_called_once_with(
        "/tmp/chakrats-local", device=device, accept_license=False
    )
    assert all("max_context" not in p for p in loaded.presets.values())


@pytest.mark.parametrize("accepted", [False, True])
def test_license_accepted_is_passed_to_yhatmodels(mocker, accepted):
    mocked = mocker.patch(
        "foundationforecast.models.chakrats_os.YHatChakraTS.from_pretrained",
        return_value=SimpleNamespace(presets={}),
    )
    ChakraTSOS(license_accepted=accepted)._load_model()
    assert mocked.call_args.kwargs["accept_license"] is accepted


def test_context_length_sets_the_window(mocker):
    loaded = SimpleNamespace(
        presets={"fast": {"multi_scale": False}, "pro": {"multi_scale": True}}
    )
    mocker.patch(
        "foundationforecast.models.chakrats_os.YHatChakraTS.from_pretrained",
        return_value=loaded,
    )
    ChakraTSOS(context_length=8192)._load_model()
    assert all(p["max_context"] == 8192 for p in loaded.presets.values())


def test_cross_series_only_without_covariates(mocker):
    model = ChakraTSOS(batch_size=4, cross_series=True)
    backend = _mock_model(mocker, model)
    df = generate_series(3, freq="D", min_length=32, max_length=32)
    model.forecast(df, h=2, freq="D")
    assert backend.forecast.call_args.kwargs["cross_series"] is True


def test_chakrats_os_forecasts_native_quantiles():
    df = generate_series(2, freq="D", min_length=60, max_length=60)
    model = ChakraTSOS(alias="ChakraTS-OS-10M", batch_size=2, license_accepted=True)
    fcst = model.forecast(df, h=5, freq="D", quantiles=[0.1, 0.5, 0.9])
    assert (fcst["ChakraTS-OS-10M-q-10"] <= fcst["ChakraTS-OS-10M"]).all()
    assert (fcst["ChakraTS-OS-10M"] <= fcst["ChakraTS-OS-10M-q-90"]).all()
    assert np.allclose(fcst["ChakraTS-OS-10M"], fcst["ChakraTS-OS-10M-q-50"])
