import numpy as np
import pandas as pd
from yhatlabs import Client

from ..core.conformal import ConformalIntervals
from ..core.exog.covariates import ExogStrategyConfig
from ..core.forecaster import ExogCapableForecaster, QuantileConverter
from ..core.quantiles import resolve_quantile_values
from ..core.utils import PanelData


def _quantile_column(q: float) -> str:
    """The SDK's column name for a quantile level: 0.5 -> "median", 0.1 -> "q10"."""
    return "median" if abs(q - 0.5) < 1e-12 else f"q{round(q * 100, 6):g}"


class ChakraTS(ExogCapableForecaster):
    """
    ChakraTS is YHat Labs' hosted time series foundation model for zero-shot
    probabilistic forecasting, served through the YHat Labs API. It reads
    known-future covariates natively and returns native quantiles. See the
    [docs](https://yhatlabs.com/models/docs) for more details.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "chakra-ts",
        preset: str | None = None,
        max_retries: int = 3,
        timeout: float = 300.0,
        alias: str = "ChakraTS",
        reuse_loaded_model: bool = True,
        exog_strategy: ExogStrategyConfig = "auto",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            api_key (str, optional): API key for the YHat Labs API. If not
                provided, the `YHAT_API_KEY` environment variable is used.
            base_url (str, optional): Base URL of the API. Defaults to the
                `YHAT_BASE_URL` environment variable, else
                https://api.yhatlabs.com.
            model (str, optional): Model name, as the API's model list shows
                it. Defaults to "chakra-ts".
            preset (str, optional): Inference preset, "fast" or "pro", on
                models that offer presets. Defaults to None, the API's default.
            max_retries (int, optional): Retries of timeouts, connection
                errors and 408 / 409 / 429 / 5xx replies, with backoff.
                Defaults to 3.
            timeout (float, optional): Seconds per request. Defaults to 300.
            alias (str, optional): Name to use for the model in output
                DataFrames and logs. Defaults to "ChakraTS".
            reuse_loaded_model (bool, optional): Accepted for API consistency
                with other forecasters. ChakraTS does not load local weights,
                so this flag has no effect. Defaults to True.
            exog_strategy (ExogStrategyConfig, optional): How exogenous
                variables in ``X_df`` are handled. Defaults to "auto", which
                passes known-future covariates to the model natively.
            prediction_intervals (ConformalIntervals | None, optional): When
                set, ``forecast()`` replaces native quantiles with conformal
                intervals calibrated on cross-validation errors of the point
                forecast. See the conformal prediction docs. Defaults to None.

        Notes:
            **Requirements:**

            - An API key from [yhatlabs.com](https://yhatlabs.com/models/signup),
              set as ``YHAT_API_KEY`` or passed as ``api_key``. Calls use
              credits under the [YHat Labs terms](https://yhatlabs.com/terms).
            - The [`yhatlabs`](https://pypi.org/project/yhatlabs/) client
              (Python 3.9+).

            **Resources:**

            - Docs: [yhatlabs.com/models/docs](https://yhatlabs.com/models/docs)
            - Open weights:
              [yhatlabs/ChakraTS-OS-10M](https://huggingface.co/yhatlabs/ChakraTS-OS-10M)

            **Technical Details:**

            - The model runs on YHat Labs' servers: no weights are downloaded,
              and the series and covariates in each call are sent to the API.
            - The native quantiles are the deciles 0.1–0.9 and the median
              (0.5) is the point forecast. Levels between deciles are
              interpolated; levels outside 0.1–0.9 are clamped to the
              outermost deciles, so for intervals wider than 80% use
              ``prediction_intervals``.
            - Known-future covariates in ``X_df`` are sent as known columns
              with their future values; non-numeric columns are read as
              categories.
        """
        super().__init__(
            reuse_loaded_model=reuse_loaded_model,
            exog_strategy=exog_strategy,
            prediction_intervals=prediction_intervals,
        )
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.preset = preset
        self.max_retries = max_retries
        self.timeout = timeout
        self.alias = alias

    def supports_native_futr_exog(self) -> bool:
        return True

    def _get_client(self) -> Client:
        return Client(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None,
        level: list[int | float] | None,
        quantiles: list[float] | None,
        horizon_df: pd.DataFrame | None = None,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        freq = self._maybe_infer_freq(df, freq)
        covariates: dict = {}
        if futr_exog_list and horizon_df is not None:
            covariates = {
                "known": list(futr_exog_list),
                "future": horizon_df[["unique_id", "ds", *futr_exog_list]],
            }
        with self._get_client() as client:
            res = client.forecast(
                df,
                h,
                model=self.model,
                quantiles="all",
                freq=freq,
                id_col="unique_id",
                time_col="ds",
                target_col="y",
                preset=self.preset,
                **covariates,
            )
        out = res.df.sort_values(["unique_id", "ds"], kind="stable")
        native = [float(q) for q in res.native_quantile_levels]
        values = np.sort(
            out[[_quantile_column(q) for q in native]].to_numpy(dtype=np.float64),
            axis=-1,
        )
        fcst_df = out[["unique_id", "ds"]].reset_index(drop=True)
        fcst_df["ds"] = pd.to_datetime(fcst_df["ds"])
        fcst_df[self.alias] = values[:, native.index(0.5)]
        qc = QuantileConverter(level=level, quantiles=quantiles)
        if qc.quantiles is None:
            return fcst_df
        resolved = resolve_quantile_values(native, values, qc.quantiles, axis=-1)
        fcst_df = self._assign_quantile_forecasts(
            fcst_df, self.alias, qc.quantiles, resolved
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
        del panel
        return self._forecast(
            df[["unique_id", "ds", "y", *futr_exog_list]],
            h,
            freq,
            level,
            quantiles,
            horizon_df,
            futr_exog_list,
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
        del panel
        return self._forecast(df[["unique_id", "ds", "y"]], h, freq, level, quantiles)
