from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from tqdm import tqdm
from yhatmodels import ChakraTS as YHatChakraTS

from ..core.conformal import ConformalIntervals
from ..core.exog.covariates import ExogStrategyConfig
from ..core.forecaster import ExogCapableForecaster, QuantileConverter
from ..core.quantiles import resolve_quantile_values
from ..core.utils import PanelData


class ChakraTSOS(ExogCapableForecaster):
    """
    ChakraTS-OS is YHat Labs' family of open time series foundation models for
    probabilistic forecasting. ChakraTS-OS-10M is a 10.6M-parameter
    decoder-only transformer over patches that reads a series together with its
    known-future covariates (attention across time and across the series'
    variables) and returns 21 native quantiles (0.01–0.99). See the
    [model card](https://huggingface.co/yhatlabs/ChakraTS-OS-10M) for more
    details.
    """

    def __init__(
        self,
        repo_id: str = "yhatlabs/ChakraTS-OS-10M",
        preset: str | None = None,
        context_length: int | None = None,
        cross_series: bool | int = False,
        batch_size: int = 64,
        alias: str = "ChakraTS-OS",
        reuse_loaded_model: bool = True,
        exog_strategy: ExogStrategyConfig = "auto",
        prediction_intervals: ConformalIntervals | None = None,
        license_accepted: bool = False,
    ):
        # ruff: noqa: E501
        """
        Args:
            repo_id (str, optional): The Hugging Face Hub model ID or a local
                directory to load the model from. Defaults to
                "yhatlabs/ChakraTS-OS-10M".
            preset (str, optional): The inference preset. "pro" reads the
                history at every patch size the model was trained on and
                averages the forecasts; "fast" reads it at the model's own patch
                size only. Defaults to None, which uses the checkpoint's default
                ("pro" for ChakraTS-OS-10M).
            context_length (int, optional): Maximum context window in steps.
                Patch size 16 reads up to this many steps; a finer size runs
                only while the history fits the window scaled to that size (8
                up to half of it, 4 up to a quarter, 2 up to an eighth). A
                smaller window, such as 8192, is faster on CPU for long
                histories. Defaults to None, which uses the checkpoint's own
                window (32768).
            cross_series (bool | int, optional): Forecast series without
                covariates 16 (or this many) at a time, so the model's
                cross-series layers read related series together. Use it only
                when the series in a call are related and end at the same time.
                Defaults to False (each series on its own).
            batch_size (int, optional): Number of series per ``forecast()``
                call. Defaults to 64.
            alias (str, optional): Name to use for the model in output
                DataFrames and logs. Defaults to "ChakraTS-OS".
            reuse_loaded_model (bool, optional): Reuse loaded weights across
                ``forecast()`` calls via the process-wide cache. Defaults to
                True.
            exog_strategy (ExogStrategyConfig, optional): How exogenous
                variables in ``X_df`` are handled. Defaults to "auto", which
                passes known-future covariates to the model natively.
            prediction_intervals (ConformalIntervals | None, optional): When
                set, ``forecast()`` replaces native quantiles with conformal
                intervals calibrated on cross-validation errors of the point
                forecast. See the conformal prediction docs. Defaults to None.
            license_accepted (bool, optional): Set to True to confirm that you
                have read and accept the ChakraTS non-commercial license of the
                weights
                (https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md);
                the weights then download with no further step. Defaults to
                False, which accepts the license once with a yhatlabs.com
                account instead (see Notes).

        Notes:
            **Requirements:**

            - ``yhatmodels>=0.1.3`` (Python 3.10+, PyTorch 2.4+).
            - The weights are free to download from Hugging Face under the
              ChakraTS **non-commercial** license (research, evaluation and
              benchmarks). Accept it in code with ``license_accepted=True``,
              or once with a yhatlabs.com account at
              https://yhatlabs.com/models/license?license=chakra-nc-1.0&model=ChakraTS-OS-10M
              (set the token that page shows as ``YHAT_MODELS_TOKEN``). It is
              checked once, before the first download; weights loaded from a
              local directory are not checked.

            **Available models:**

            | Model ID                                                                      | Parameters | Future covariates |
            | ----------------------------------------------------------------------------- | ---------- | ----------------- |
            | [`yhatlabs/ChakraTS-OS-10M`](https://huggingface.co/yhatlabs/ChakraTS-OS-10M) | ~10.6M     | Yes               |

            **Resources:**

            - HuggingFace: [yhatlabs/ChakraTS-OS-10M](https://huggingface.co/yhatlabs/ChakraTS-OS-10M)
            - Package: [yhatmodels](https://pypi.org/project/yhatmodels/)

            **Technical Details:**

            - The model is loaded onto the best available device (GPU if
              available, otherwise CPU).
            - The native quantile grid spans 0.01–0.99, so the nine deciles and
              most requested levels need no extrapolation. The median (0.5) is
              the point forecast.
            - The checkpoint's defaults are kept: sign-flip averaging, a
              nonnegativity clip for series whose history is nonnegative, and
              integer rounding for series whose history is integer-valued.
            - NaN values in the context are treated as missing observations.
            - Non-numeric covariates (strings, categoricals) are passed as
              categories and target-encoded by ``yhatmodels``.
        """
        super().__init__(
            reuse_loaded_model=reuse_loaded_model,
            exog_strategy=exog_strategy,
            prediction_intervals=prediction_intervals,
        )
        self.repo_id = repo_id
        self.preset = preset
        self.context_length = context_length
        self.cross_series = cross_series
        self.batch_size = batch_size
        self.alias = alias
        self.license_accepted = license_accepted
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self) -> YHatChakraTS:
        model = YHatChakraTS.from_pretrained(
            self.repo_id, device=self.device, accept_license=self.license_accepted
        )
        if self.context_length is not None:
            model.presets = {
                name: dict(settings, max_context=self.context_length)
                for name, settings in model.presets.items()
            }
        return model

    @contextmanager
    def _get_model(self) -> YHatChakraTS:
        with self._cached_model(self._load_model) as model:
            yield model

    def supports_native_futr_exog(self) -> bool:
        return True

    def _to_known(
        self,
        batch: list[torch.Tensor],
        uids: list | np.ndarray,
        df: pd.DataFrame,
        horizon_df: pd.DataFrame,
        futr_exog_list: list[str],
        h: int,
    ) -> list[dict[str, np.ndarray]]:
        """One ``{column: values}`` dict per series, each ``len(history) + h``
        long. Non-numeric columns keep their values, so ``yhatmodels`` reads
        them as categories."""
        known = []
        for ts, uid in zip(batch, uids, strict=True):
            hist = df.loc[df["unique_id"] == uid, futr_exog_list]
            hor = horizon_df.loc[horizon_df["unique_id"] == uid, futr_exog_list]
            if len(hor) != h:
                raise ValueError("Horizon exog length mismatch.")
            if len(hist) != len(ts):
                raise ValueError("History exog length mismatch.")
            columns = {}
            for col in futr_exog_list:
                values = np.concatenate([hist[col].to_numpy(), hor[col].to_numpy()])
                if is_numeric_dtype(values.dtype) and not is_bool_dtype(values.dtype):
                    values = values.astype(np.float32)
                columns[col] = values
            known.append(columns)
        return known

    def _forecast_batch(
        self,
        model: YHatChakraTS,
        batch: list[torch.Tensor],
        h: int,
        known: list[dict[str, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Native quantiles shaped ``(n_series, h, n_levels)``."""
        values = [ts.detach().to(dtype=torch.float32).cpu().numpy() for ts in batch]
        # covariate rows are read per series, so grouping applies to the univariate path only
        extra: dict[str, Any] = (
            {"known": known}
            if known is not None
            else {"cross_series": self.cross_series}
        )
        out = model.forecast(values, h, quantiles="all", preset=self.preset, **extra)
        return np.stack([np.asarray(q, dtype=np.float32) for q in out], axis=0)

    def _assign_native_quantiles(
        self,
        model: YHatChakraTS,
        fcst_df: pd.DataFrame,
        quantiles: np.ndarray,
        level: list[int | float] | None,
        requested: list[float] | None,
    ) -> pd.DataFrame:
        native = [float(q) for q in model.info["native_quantile_levels"]]
        quantiles = np.sort(quantiles, axis=-1)
        qc = QuantileConverter(level=level, quantiles=requested)
        fcst_df[self.alias] = quantiles[..., native.index(0.5)].reshape(-1, 1)
        if qc.quantiles is None:
            return fcst_df
        resolved = resolve_quantile_values(native, quantiles, qc.quantiles, axis=-1)
        fcst_df = self._assign_quantile_forecasts(
            fcst_df,
            self.alias,
            qc.quantiles,
            resolved,
        )
        return qc.maybe_convert_quantiles_to_level(fcst_df, models=[self.alias])

    def _forecast_native_futr_exog(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None,
        level: list[int | float] | None,
        quantiles: list[float] | None,
        panel: PanelData | None,
        horizon_df: pd.DataFrame,
        futr_exog_list: list[str],
    ) -> pd.DataFrame | None:
        dataset = self._make_timeseries_dataset(
            df[["unique_id", "ds", "y"]],
            batch_size=self.batch_size,
            dtype=torch.float32,
            panel=panel,
        )
        fcst_df = horizon_df[["unique_id", "ds"]].copy()
        uids = np.asarray(dataset.uids)
        forecasts: list[np.ndarray] = []
        with self._get_model() as model:
            for batch in tqdm(dataset):
                start = (dataset.current_batch - 1) * dataset.batch_size
                known = self._to_known(
                    batch,
                    uids[start : start + len(batch)],
                    df,
                    horizon_df,
                    futr_exog_list,
                    h,
                )
                forecasts.append(self._forecast_batch(model, batch, h, known))
            return self._assign_native_quantiles(
                model, fcst_df, np.concatenate(forecasts, axis=0), level, quantiles
            )

    def _forecast_univariate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        panel: PanelData | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        dataset = self._make_timeseries_dataset(
            df, batch_size=self.batch_size, dtype=torch.float32, panel=panel
        )
        fcst_df = dataset.make_future_dataframe(h=h, freq=freq)
        forecasts: list[np.ndarray] = []
        with self._get_model() as model:
            for batch in tqdm(dataset):
                forecasts.append(self._forecast_batch(model, batch, h))
            return self._assign_native_quantiles(
                model, fcst_df, np.concatenate(forecasts, axis=0), level, quantiles
            )
