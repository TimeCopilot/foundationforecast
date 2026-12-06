import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.helpers import generate_series
from foundationforecast.models.chakrats import ChakraTS, _quantile_column

pytestmark = pytest.mark.models

DECILES = [round(0.1 * i, 1) for i in range(1, 10)]


class _FakeClient:
    """Stands in for ``yhatlabs.Client``: each quantile column holds its own level."""

    calls: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def forecast(self, data, h, **kwargs):
        _FakeClient.calls.append(
            {"client": self.kwargs, "data": data, "h": h, **kwargs}
        )
        rows = []
        for uid, g in data.groupby("unique_id", sort=False):
            future = pd.date_range(g["ds"].max(), periods=h + 1, freq=kwargs["freq"])[
                1:
            ]
            rows.append(
                pd.DataFrame(
                    {"unique_id": uid, "ds": future}
                    | {_quantile_column(q): q for q in DECILES}
                )
            )
        return SimpleNamespace(
            df=pd.concat(rows, ignore_index=True), native_quantile_levels=DECILES
        )


@pytest.fixture
def fake_client(mocker):
    _FakeClient.calls = []
    mocker.patch("foundationforecast.models.chakrats.Client", _FakeClient)
    return _FakeClient


def test_native_quantiles_map_to_requested_levels(fake_client):
    df = generate_series(3, freq="D", min_length=32, max_length=32)
    fcst = ChakraTS().forecast(df, h=4, freq="D", quantiles=[0.1, 0.25, 0.9])
    assert len(fcst) == 3 * 4
    assert np.allclose(fcst["ChakraTS"], 0.5)
    assert np.allclose(fcst["ChakraTS-q-10"], 0.1)
    assert np.allclose(fcst["ChakraTS-q-25"], 0.25)  # interpolated between deciles
    assert np.allclose(fcst["ChakraTS-q-90"], 0.9)
    call = fake_client.calls[-1]
    assert call["quantiles"] == "all" and call["model"] == "chakra-ts"
    assert "known" not in call and list(call["data"].columns) == [
        "unique_id",
        "ds",
        "y",
    ]


def test_levels_become_intervals(fake_client):
    df = generate_series(2, freq="D", min_length=32, max_length=32)
    fcst = ChakraTS(alias="hosted").forecast(df, h=3, freq="D", level=[80])
    assert np.allclose(fcst["hosted-lo-80"], 0.1)
    assert np.allclose(fcst["hosted-hi-80"], 0.9)


def test_known_covariates_are_sent_with_their_future(fake_client):
    n, h = 32, 3
    rng = np.random.default_rng(0)
    ds = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "unique_id": "A",
            "ds": ds,
            "y": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "cat": ["a", "b"] * (n // 2),
        }
    )
    futr = pd.date_range(ds[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    X_df = pd.DataFrame(
        {"unique_id": "A", "ds": futr, "x1": rng.normal(size=h), "cat": "a"}
    )

    fcst = ChakraTS().forecast(df, h=h, freq="D", X_df=X_df)
    assert fcst.shape[0] == h and fcst["ChakraTS"].notna().all()
    call = fake_client.calls[-1]
    assert call["known"] == ["x1", "cat"]
    assert list(call["future"].columns) == ["unique_id", "ds", "x1", "cat"]
    assert len(call["future"]) == h and len(call["data"]) == n


def test_client_settings_and_model_pass_through(fake_client):
    df = generate_series(1, freq="D", min_length=32, max_length=32)
    ChakraTS(
        api_key="k",
        base_url="http://localhost:8787",
        model="chakra-ts",
        preset="pro",
        max_retries=1,
        timeout=10.0,
    ).forecast(df, h=2, freq="D")
    call = fake_client.calls[-1]
    assert call["client"] == {
        "api_key": "k",
        "base_url": "http://localhost:8787",
        "timeout": 10.0,
        "max_retries": 1,
    }
    assert call["preset"] == "pro"


@pytest.mark.skipif(
    not os.environ.get("YHAT_API_KEY"), reason="hosted model: needs YHAT_API_KEY"
)
def test_chakrats_forecasts_through_the_api():
    df = generate_series(2, freq="D", min_length=60, max_length=60)
    fcst = ChakraTS().forecast(df, h=5, freq="D", quantiles=[0.1, 0.5, 0.9])
    assert len(fcst) == 10
    assert (fcst["ChakraTS-q-10"] <= fcst["ChakraTS"]).all()
    assert (fcst["ChakraTS"] <= fcst["ChakraTS-q-90"]).all()
    assert np.allclose(fcst["ChakraTS"], fcst["ChakraTS-q-50"])
