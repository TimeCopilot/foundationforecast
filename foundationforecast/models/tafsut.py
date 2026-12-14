from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from tafsut import TafsutAdapter, TafsutModel
from tafsut import forecast as tafsut_forecast
from tqdm import tqdm

from ..core.conformal import ConformalIntervals
from ..core.exog.covariates import ExogStrategyConfig
from ..core.forecaster import ExogCapableForecaster, QuantileConverter, _DataProcessor
from ..core.quantiles import resolve_quantile_values
from ..core.utils import PanelData


class Tafsut(ExogCapableForecaster, _DataProcessor):
    """
    Tafsut is a zero-shot probabilistic time series foundation model.
    It uses a patch-based transformer encoder to produce nine forecast quantiles
    per step from up to 32,768 historical observations. See the
    [official repo](https://github.com/Tafsut-FM/tafsut) and
    [FEV model card](https://huggingface.co/Tafsut-FM/tafsut-fev) for
    more details.
    """

    def __init__(
        self,
        repo_id: str = "Tafsut-FM/tafsut-fev",
        context_length: int = 32_768,
        batch_size: int = 64,
        alias: str = "Tafsut",
        reuse_loaded_model: bool = True,
        exog_strategy: ExogStrategyConfig = "auto",
        prediction_intervals: ConformalIntervals | None = None,
        *,
        adapter_repo_id: str | None = "Tafsut-FM/tafsut-adapter",
    ):
        """
        Initialize Tafsut time series foundation model.

        Args:
            repo_id (str, optional): The Hugging Face Hub model ID or local path to
                load the Tafsut model from. Defaults to
                "Tafsut-FM/tafsut-fev".
            context_length (int, optional): Maximum context length (input window
                size) for the model. Controls how much history is used for each
                forecast. Defaults to 32,768. Inputs longer than this are
                truncated to the most recent observations.
            batch_size (int, optional): Batch size for inference. Defaults to 64.
                Adjust based on available memory and model size.
            alias (str, optional): Name to use for the model in output DataFrames
                and logs. Defaults to "Tafsut".
            prediction_intervals (ConformalIntervals | None, optional): When set,
                ``forecast()`` replaces native quantiles with conformal intervals
                calibrated on cross-validation errors of the point forecast. See
                the conformal prediction docs. Defaults to None.
            reuse_loaded_model (bool, optional): When True (default), reuse
                loaded checkpoint weights across repeated ``forecast()`` calls
                via the process-wide LRU cache. Set to False to load and
                release weights on every call.
            adapter_repo_id: Hub ID or local path for the pretrained covariate
                adapter. The default adapter loads only when using covariates.
                Set to None to disable the adapter.

        Notes:
            **Resources:**

            - GitHub: [Tafsut-FM/tafsut](https://github.com/Tafsut-FM/tafsut)
            - Hugging Face: [Tafsut FEV](https://huggingface.co/Tafsut-FM/tafsut-fev)

            **Technical Details:**

            - The model is loaded onto the best available device (GPU if
              available, otherwise CPU).
            - Tafsut outputs nine fixed quantiles (0.1 through 0.9).
            - Missing values in the context are handled natively via NaN.
            - The adapter uses up to 16 numeric covariate columns, 8,192 recent
              history steps, and a horizon of up to 1,024 steps.
        """
        super().__init__(
            reuse_loaded_model=reuse_loaded_model,
            exog_strategy=exog_strategy,
            prediction_intervals=prediction_intervals,
        )
        self.repo_id = repo_id
        self.adapter_repo_id = adapter_repo_id
        self.context_length = context_length
        self.batch_size = batch_size
        self.alias = alias
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32

    def _load_model(self) -> TafsutModel:
        model = TafsutModel.from_pretrained(self.repo_id, device=self.device)
        model.eval()
        return model

    @contextmanager
    def _get_model(self) -> Iterator[TafsutModel]:
        with self._cached_model(self._load_model) as model:
            yield model

    @contextmanager
    def _get_model_with_adapter(
        self,
    ) -> Iterator[tuple[TafsutModel, TafsutAdapter]]:
        adapter_repo_id = self.adapter_repo_id
        assert adapter_repo_id is not None

        def load() -> tuple[TafsutModel, TafsutAdapter]:
            model = self._load_model()
            adapter = TafsutAdapter.from_pretrained(adapter_repo_id, device=self.device)
            adapter.eval()
            return model, adapter

        key = f"{self._model_cache_prefix()}:adapter:{adapter_repo_id}:{self.device}"
        with self._cached_model(load, cache_key=key) as pair:
            yield pair

    def supports_native_futr_exog(self) -> bool:
        return self.adapter_repo_id is not None

    def _batch_context(self, batch: list[torch.Tensor]) -> np.ndarray:
        context = self._prepare_and_validate_context(batch)
        return context[:, -self.context_length :].detach().cpu().numpy()

    @staticmethod
    def _as_sorted_quantiles(forecast: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(forecast, torch.Tensor):
            forecast = forecast.detach().cpu().numpy()
        return np.sort(forecast, axis=-1)

    def _format_forecast(
        self,
        fcst_df: pd.DataFrame,
        forecasts: list[np.ndarray],
        supported_quantiles: list[float],
        level: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> pd.DataFrame:
        qc = QuantileConverter(level=level, quantiles=quantiles)
        values = np.concatenate(forecasts, axis=0)
        fcst_df[self.alias] = values[..., supported_quantiles.index(0.5)].reshape(-1)
        if qc.quantiles is not None:
            resolved = resolve_quantile_values(
                supported_quantiles, values, qc.quantiles
            )
            fcst_df = self._assign_quantile_forecasts(
                fcst_df, self.alias, qc.quantiles, resolved
            )
            fcst_df = qc.maybe_convert_quantiles_to_level(fcst_df, models=[self.alias])
        return fcst_df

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
    ) -> pd.DataFrame:
        freq = self._maybe_infer_freq(df, freq)
        dataset = self._make_timeseries_dataset(
            df, batch_size=self.batch_size, dtype=self.dtype, panel=panel
        )
        fcst_df = dataset.make_future_dataframe(h=h, freq=freq)

        # Verify the forecast grid and put future covariates in dataset order.
        horizon_keys = pd.MultiIndex.from_arrays(
            [horizon_df["unique_id"], pd.to_datetime(horizon_df["ds"])]
        )
        positions = horizon_keys.get_indexer(pd.MultiIndex.from_frame(fcst_df))
        if (positions < 0).any():
            raise ValueError(
                "X_df timestamps must match the forecast grid for each series."
            )
        uids = np.asarray(dataset.uids)
        n_covariates = len(futr_exog_list)
        future = (
            horizon_df.iloc[positions][futr_exog_list]
            .to_numpy(dtype=np.float32, na_value=np.nan)
            .reshape(len(uids), h, n_covariates)
            .swapaxes(1, 2)
        )
        history = df.groupby("unique_id", observed=True)[futr_exog_list]

        forecasts = []
        with self._get_model_with_adapter() as (model, adapter):
            forecast_source: (
                TafsutModel | Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
            ) = model
            quantile_levels = None
            if isinstance(model, TafsutModel):
                # The legacy format supplies quantiles through the SDK's callable API.
                def forecast_legacy(
                    context: torch.Tensor, mask: torch.Tensor, horizon: int
                ) -> torch.Tensor:
                    return tafsut_forecast(
                        model, context, context_mask=mask, horizon=horizon
                    )

                forecast_source = forecast_legacy
                quantile_levels = list(model.cfg.quantiles)

            for batch in tqdm(dataset):
                context = self._batch_context(batch)
                width = context.shape[-1]
                start = (dataset.current_batch - 1) * dataset.batch_size
                end = start + len(batch)
                past = np.full((len(batch), n_covariates, width), np.nan, np.float32)
                for row, uid in enumerate(uids[start:end]):
                    values = (
                        history.get_group(uid)
                        .iloc[-width:]
                        .to_numpy(dtype=np.float32, na_value=np.nan)
                    )
                    past[row, :, -len(values) :] = values.T
                prediction = tafsut_forecast(
                    forecast_source,
                    context,
                    horizon=h,
                    adapter=adapter,
                    past_covariates=past,
                    future_covariates=future[start:end],
                    quantile_levels=quantile_levels,
                )
                forecasts.append(self._as_sorted_quantiles(prediction))
            supported_quantiles = list(adapter.cfg.quantiles)

        return self._format_forecast(
            fcst_df, forecasts, supported_quantiles, level, quantiles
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
            df, batch_size=self.batch_size, dtype=self.dtype, panel=panel
        )
        fcst_df = dataset.make_future_dataframe(h=h, freq=freq)
        with self._get_model() as model:
            supported_quantiles = list(model.cfg.quantiles)
            forecasts = [
                self._as_sorted_quantiles(
                    tafsut_forecast(model, self._batch_context(batch), horizon=h)
                )
                for batch in tqdm(dataset)
            ]
        return self._format_forecast(
            fcst_df, forecasts, supported_quantiles, level, quantiles
        )
