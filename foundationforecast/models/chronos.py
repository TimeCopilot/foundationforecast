from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from chronos import (
    BaseChronosPipeline,
    Chronos2Pipeline,
    Chronos3Pipeline,
    ChronosBoltPipeline,
    ChronosPipeline,
)
from tqdm import tqdm

from ..core.conformal import ConformalIntervals
from ..core.exog.covariates import ExogStrategyConfig
from ..core.forecaster import ExogCapableForecaster, QuantileConverter
from ..core.quantiles import (
    DEFAULT_NATIVE_QUANTILE_RANGE,
    backend_quantile_levels,
    select_clipped_quantile_values,
)
from ..core.utils import PanelData, TimeSeriesDataset, process_panel_from_df


@dataclass
class ChronosFinetuningConfig:
    """Configuration for finetuning a Chronos pipeline before forecasting.

    Pass an instance to the ``Chronos`` constructor; when you call
    ``forecast()``, the model is finetuned on the context data before
    predicting. The forecast horizon ``h`` from ``forecast(df, h, ...)`` is
    used as ``prediction_length`` for the internal ``fit()``. Parameters are
    passed through to the chronos pipeline's ``fit()``, with ``finetune_steps``
    mapped to the library's ``num_steps``.

    Attributes:
        finetune_steps: Number of training steps. Passed to the pipeline as
            ``num_steps``. Defaults to 1000.
        learning_rate: Optimizer learning rate. Defaults to None (chronos
            uses 1e-6; for LoRA, 1e-5 is recommended).
        batch_size: Training batch size for finetuning. Defaults to None
            (chronos uses 256). The ``batch_size`` on ``Chronos`` is for
            inference only.
        finetune_mode: ``"full"`` (full parameter update) or ``"lora"``
            (low-rank adaptation). Defaults to None (chronos uses ``"full"``).
        lora_config: LoRA configuration when ``finetune_mode="lora"``. Defaults
            to None. See the Chronos-2 quickstart for details.
        save_path: If set, the finetuned model is saved to this directory (path
            or str). Use this same path as ``repo_id`` when creating
            ``Chronos(repo_id=save_path, finetuning_config=None)`` for
            subsequent forecasting without finetuning.

    Notes:
        - Based on the [Chronos-2 quickstart](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-2-quickstart.ipynb).
    """

    finetune_steps: int = 1000
    learning_rate: float | None = None
    batch_size: int | None = None
    finetune_mode: Literal["full", "lora"] | None = None
    lora_config: Any = None
    save_path: str | Path | None = None


_GroupedPipelines = (Chronos2Pipeline, Chronos3Pipeline)


def _is_daily_or_coarser(freq: str) -> bool:
    """Whether a step of ``freq`` spans at least a day (calendar-aware)."""
    monday = pd.Timestamp("2001-01-01")
    return monday + pd.tseries.frequencies.to_offset(freq) >= pd.Timestamp("2001-01-02")


class _QuantileBatchPredictor:
    """Call ``model.predict_quantiles`` per batch, backing off on CUDA OOM.

    When ``pass_batch_size`` is set (Chronos-2 and Chronos-3 pipelines accept a
    ``batch_size`` inference argument), it is forwarded on every call. When
    ``adaptive_batch_size`` is also set, a ``torch.cuda.OutOfMemoryError``
    halves the inference batch size and retries. The reduced size is kept for
    later batches. Otherwise, or when the batch size cannot be halved further,
    the error is re-raised.

    Cross-learning must not adapt: upstream groups series within each
    inference batch, so a smaller batch would change the forecasts.
    """

    def __init__(
        self,
        model: Any,
        *,
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int,
        pass_batch_size: bool,
        adaptive_batch_size: bool,
        predict_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.kwargs: dict[str, Any] = {
            "prediction_length": prediction_length,
            "quantile_levels": quantile_levels,
            **(predict_kwargs or {}),
        }
        self.batch_size = batch_size
        self.pass_batch_size = pass_batch_size
        self.adaptive_batch_size = pass_batch_size and adaptive_batch_size

    def __call__(self, batch: Any) -> Any:
        kwargs = dict(self.kwargs)
        if self.pass_batch_size:
            kwargs["batch_size"] = self.batch_size
        while True:
            try:
                return self.model.predict_quantiles(batch, **kwargs)
            except torch.cuda.OutOfMemoryError:
                if not self.adaptive_batch_size or self.batch_size < 2:
                    raise
                self.batch_size //= 2
                kwargs["batch_size"] = self.batch_size


class Chronos(ExogCapableForecaster):
    """
    Chronos models are large pre-trained models for time series forecasting,
    supporting both probabilistic and point forecasts. See the
    [official repo](https://github.com/amazon-science/chronos-forecasting)
    for more details.
    """

    def __init__(
        self,
        repo_id: str = "amazon/chronos-t5-large",
        batch_size: int = 16,
        alias: str = "Chronos",
        dtype: torch.dtype = torch.float32,
        finetuning_config: ChronosFinetuningConfig | None = None,
        reuse_loaded_model: bool = True,
        exog_strategy: ExogStrategyConfig = "auto",
        prediction_intervals: ConformalIntervals | None = None,
        cross_learning: bool = False,
    ):
        # ruff: noqa: E501
        """
        Args:
            repo_id (str, optional): The Hugging Face Hub model ID or local
                path to load the Chronos model from. Examples include
                "amazon/chronos-t5-tiny", "amazon/chronos-t5-large", or a
                local directory. You can also pass a path where a finetuned
                model was saved (see ``finetuning_config.save_path``); use
                that path as ``repo_id`` with ``finetuning_config=None`` to
                reuse the saved model. Defaults to "amazon/chronos-t5-large".
                See the full list of available models at
                [Hugging Face](https://huggingface.co/collections/
                amazon/chronos-models-65f1791d630a8d57cb718444)
            batch_size (int, optional): Batch size to use for inference only.
                Larger models may require smaller batch sizes due to GPU
                memory constraints. Defaults to 16. For Chronos-Bolt models,
                higher batch sizes (e.g., 256) are possible. When finetuning,
                use ``finetuning_config.batch_size`` to set the training
                batch size (optional; library default when not set).
            alias (str, optional): Name to use for the model in output
                DataFrames and logs. Defaults to "Chronos".
            dtype (torch.dtype, optional): Data type for model weights and
                input tensors. Defaults to torch.float32 for numerical
                precision. Use torch.bfloat16 for reduced memory usage on
                supported hardware.
            finetuning_config (ChronosFinetuningConfig | None, optional): If
                provided, the model is finetuned on the forecast context
                data before predicting. Set ``save_path`` on the config to
                save the finetuned model; then use that path as ``repo_id``
                with ``finetuning_config=None`` for later forecasts. See
                ChronosFinetuningConfig and the
                [Chronos-2 quickstart](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-2-quickstart.ipynb)
                for parameter details.
            prediction_intervals (ConformalIntervals | None, optional): When set,
                ``forecast()`` replaces native quantiles with conformal intervals
                calibrated on cross-validation errors of the point forecast. See
                the conformal prediction docs. Defaults to None.
            reuse_loaded_model (bool, optional): When True (default), reuse
                loaded checkpoint weights across repeated ``forecast()`` calls
                via the process-wide LRU cache. Set to False to load and
                release weights on every call. Ignored when
                ``finetuning_config`` is set.
            cross_learning (bool, optional): Chronos-2 and Chronos-3 only. When
                True, the series in an inference batch share information, so a
                series' forecast depends on the other series in its batch and
                on ``batch_size``. Defaults to False: each series is forecast
                on its own. Chronos-3 itself defaults to True.

        Notes:
            **Available models:**

            | Model ID                                                               | Parameters |
            | ---------------------------------------------------------------------- | ---------- |
            | [`amazon/chronos-3-large`](https://huggingface.co/amazon/chronos-3-large)   | 1.5B         |
            | [`amazon/chronos-3-base`](https://huggingface.co/amazon/chronos-3-base)   | 473M         |
            | [`amazon/chronos-3-small`](https://huggingface.co/amazon/chronos-3-small)   | 156M         |
            | [`amazon/chronos-3-mini`](https://huggingface.co/amazon/chronos-3-mini)   | 46M         |
            | [`amazon/chronos-3-tiny`](https://huggingface.co/amazon/chronos-3-tiny)   | 25M         |
            | [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2)   | 120M         |
            | [`autogluon/chronos-2-synth`](https://huggingface.co/autogluon/chronos-2-synth)   | 120M         |
            | [`autogluon/chronos-2-small`](https://huggingface.co/autogluon/chronos-2-small)   | 28M         |
            | [`amazon/chronos-bolt-tiny`](https://huggingface.co/amazon/chronos-bolt-tiny)   | 9M         |
            | [`amazon/chronos-bolt-mini`](https://huggingface.co/amazon/chronos-bolt-mini)   | 21M        |
            | [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small) | 48M        |
            | [`amazon/chronos-bolt-base`](https://huggingface.co/amazon/chronos-bolt-base)   | 205M       |
            | [`amazon/chronos-t5-tiny`](https://huggingface.co/amazon/chronos-t5-tiny)   | 8M         |
            | [`amazon/chronos-t5-mini`](https://huggingface.co/amazon/chronos-t5-mini)   | 20M        |
            | [`amazon/chronos-t5-small`](https://huggingface.co/amazon/chronos-t5-small) | 46M        |
            | [`amazon/chronos-t5-base`](https://huggingface.co/amazon/chronos-t5-base)   | 200M       |
            | [`amazon/chronos-t5-large`](https://huggingface.co/amazon/chronos-t5-large) | 710M       |

            **Academic Reference:**

            - Paper: [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815)

            **Resources:**

            - GitHub: [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
            - HuggingFace: [amazon/chronos-models](https://huggingface.co/collections/amazon/chronos-models-65f1791d630a8d57cb718444)
            - Chronos-3: [blog post](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language) and [model collection](https://huggingface.co/collections/amazon/chronos-3-models)

            **Technical Details:**

            - Chronos-3 forecasts 103 native quantiles (0.001 to 0.999) and reads
              known-future covariates natively. It cannot be finetuned. Text
              steering and aggregate forecasts are not exposed.

            - The model is loaded onto the best available device (GPU if
              available, otherwise CPU).
            - For best performance with large models (e.g., "chronos-t5-large"),
              a CUDA-compatible GPU is recommended.
            - Model weights and input tensors use dtype (default: torch.float32)
              for numerical precision. Can be overridden via the dtype parameter.

        """
        self.repo_id = repo_id
        self.batch_size = batch_size
        self.alias = alias
        self.dtype = dtype
        super().__init__(
            reuse_loaded_model=reuse_loaded_model,
            exog_strategy=exog_strategy,
            prediction_intervals=prediction_intervals,
        )
        self.finetuning_config = finetuning_config
        self.cross_learning = cross_learning

    def supports_native_futr_exog(self) -> bool:
        name = Path(self.repo_id).name.lower()
        return "chronos-2" in name or "chronos-3" in name

    def _predict_kwargs(
        self,
        model: BaseChronosPipeline,
        freq: str | None,
    ) -> dict[str, Any]:
        """Inference arguments only Chronos-2 and Chronos-3 accept."""
        if not isinstance(model, _GroupedPipelines):
            return {}
        kwargs: dict[str, Any] = {"cross_learning": self.cross_learning}
        if isinstance(model, Chronos3Pipeline) and freq is not None:
            # predict_df enables this for daily or coarser data; match it so
            # forecasts with and without covariates use the same model setup.
            kwargs["trend_differencing"] = _is_daily_or_coarser(freq)
        return kwargs

    def _to_chronos2_df(
        self,
        df: pd.DataFrame,
        futr_exog_list: list[str],
    ) -> pd.DataFrame:
        out = df[["unique_id", "ds", "y", *futr_exog_list]].copy()
        return out.rename(
            columns={"unique_id": "item_id", "ds": "timestamp", "y": "target"},
        )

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
        if not self.supports_native_futr_exog():
            return None
        freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=level, quantiles=quantiles)
        # ``df`` and ``horizon_df`` are sorted in ``prepare_futr_exog_context``.
        context_df = self._to_chronos2_df(df, futr_exog_list)
        future_df = horizon_df[["unique_id", "ds", *futr_exog_list]].rename(
            columns={"unique_id": "item_id", "ds": "timestamp"},
        )
        if qc.quantiles is not None:
            quantile_levels = sorted(set([*qc.quantiles, 0.5]))
        else:
            quantile_levels = [0.5]
        with self._get_model() as model:
            if not isinstance(model, _GroupedPipelines):
                return None
            model = self._maybe_finetune(model, df, h, panel=panel)
            pred = model.predict_df(
                context_df,
                future_df=future_df,
                prediction_length=h,
                quantile_levels=quantile_levels,
                batch_size=self.batch_size,
                cross_learning=self.cross_learning,
                freq=freq,
            )
        fcst_df = horizon_df[["unique_id", "ds"]].copy()
        if "predictions" in pred.columns:
            point = pred["predictions"].to_numpy()
        elif "0.5" in pred.columns:
            point = pred["0.5"].to_numpy()
        else:
            num_cols = [
                c for c in pred.columns if c not in ("item_id", "timestamp", "target")
            ]
            point = pred[num_cols[0]].to_numpy()
        fcst_df[self.alias] = point
        if qc.quantiles is not None:
            for q in qc.quantiles:
                q_key = str(q)
                if q_key in pred.columns:
                    from ..core.quantiles import quantile_column_name

                    fcst_df[quantile_column_name(self.alias, q)] = pred[
                        q_key
                    ].to_numpy()
        if qc.level_was_provided:
            fcst_df = qc.maybe_convert_quantiles_to_level(fcst_df, models=[self.alias])
        return fcst_df

    def _model_cache_prefix(self) -> str | None:
        if self.finetuning_config is not None:
            return None
        return f"chronos:{self.repo_id}:{self.dtype}"

    def _model_cache_key(self) -> str | None:
        return self._model_cache_prefix()

    @staticmethod
    def _build_fit_inputs_from_df(
        df: pd.DataFrame,
        panel: PanelData | None = None,
    ) -> list[dict[str, Any]]:
        """Build list of fit inputs from a DataFrame (unique_id, ds, y)."""
        if panel is None:
            panel = process_panel_from_df(df)
        return [{"target": arr} for arr in panel.series_arrays]

    def _maybe_finetune(
        self,
        model: BaseChronosPipeline,
        df: pd.DataFrame,
        h: int,
        panel: PanelData | None = None,
    ) -> BaseChronosPipeline:
        """If finetuning_config is set, finetune the model on df and return it."""
        if self.finetuning_config is None:
            return model
        if isinstance(model, Chronos3Pipeline):
            raise ValueError(
                f"Finetuning is not supported for Chronos-3 ({self.repo_id}); "
                "set finetuning_config=None."
            )
        if not hasattr(model, "fit"):
            raise ValueError(
                f"Finetuning is not supported for model {self.repo_id}; "
                "the loaded pipeline has no fit method."
            )
        train_inputs = self._build_fit_inputs_from_df(df, panel=panel)
        fit_kwargs: dict[str, Any] = {
            "inputs": train_inputs,
            "prediction_length": h,
            "num_steps": self.finetuning_config.finetune_steps,
        }
        if self.finetuning_config.learning_rate is not None:
            fit_kwargs["learning_rate"] = self.finetuning_config.learning_rate
        if self.finetuning_config.batch_size is not None:
            fit_kwargs["batch_size"] = self.finetuning_config.batch_size
        if self.finetuning_config.finetune_mode is not None:
            fit_kwargs["finetune_mode"] = self.finetuning_config.finetune_mode
        if self.finetuning_config.lora_config is not None:
            fit_kwargs["lora_config"] = self.finetuning_config.lora_config
        if self.finetuning_config.save_path is not None:
            sp = Path(self.finetuning_config.save_path)
            fit_kwargs["output_dir"] = str(sp.parent)
            fit_kwargs["finetuned_ckpt_name"] = sp.name
        return model.fit(**fit_kwargs)

    def _load_model(self) -> BaseChronosPipeline:
        device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        repo_path = Path(self.repo_id)
        # LoRA checkpoints save adapter_config.json; BaseChronosPipeline.from_pretrained
        # uses AutoConfig and fails. Chronos2Pipeline.from_pretrained handles LoRA via PEFT.
        load_kwargs: dict[str, Any] = {}
        if repo_path.is_dir() and (repo_path / "adapter_config.json").exists():
            # peft only imports an adapter's base model class from allowlisted
            # packages, and Chronos-2 adapters point at ``chronos.chronos2.model``.
            from peft.auto import get_default_import_allowlist

            cls = Chronos2Pipeline
            load_kwargs["import_allowlist"] = [
                *get_default_import_allowlist(),
                "chronos",
            ]
        else:
            cls = BaseChronosPipeline
        return cls.from_pretrained(
            self.repo_id,
            device_map=device_map,
            torch_dtype=self.dtype,
            **load_kwargs,
        )

    @contextmanager
    def _get_model(self) -> BaseChronosPipeline:
        with self._cached_model(
            self._load_model,
            cache_key=self._model_cache_key(),
        ) as model:
            yield model

    @staticmethod
    def _quantile_range(model: BaseChronosPipeline) -> tuple[float, float]:
        qs = getattr(model, "quantiles", None)
        if qs:
            return float(min(qs)), float(max(qs))
        return DEFAULT_NATIVE_QUANTILE_RANGE

    def _predict(
        self,
        model: BaseChronosPipeline,
        dataset: TimeSeriesDataset,
        h: int,
        quantiles: list[float] | None,
        freq: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """handles distinction between predict and predict_quantiles"""
        predict_kwargs = self._predict_kwargs(model, freq)
        grouped = isinstance(model, _GroupedPipelines)
        if quantiles is not None:
            q_min, q_max = self._quantile_range(model)
            backend_qs = backend_quantile_levels(
                quantiles,
                q_min=q_min,
                q_max=q_max,
                include_median=False,
            )
            predict_quantiles = _QuantileBatchPredictor(
                model,
                prediction_length=h,
                quantile_levels=backend_qs,
                batch_size=self.batch_size,
                pass_batch_size=grouped,
                adaptive_batch_size=not self.cross_learning,
                predict_kwargs=predict_kwargs,
            )
            fcsts = [predict_quantiles(batch) for batch in tqdm(dataset)]
            fcsts_quantiles, fcsts_mean = zip(*fcsts, strict=False)
            if grouped:
                fcsts_mean = [f_mean for fcst in fcsts_mean for f_mean in fcst]  # type: ignore
                fcsts_quantiles = [
                    f_quantile
                    for fcst in fcsts_quantiles
                    for f_quantile in fcst  # type: ignore
                ]
            fcsts_mean_np = torch.cat(fcsts_mean).numpy()
            fcsts_quantiles_np = torch.cat(fcsts_quantiles).numpy()
            # After concat, all pipelines use (batch, horizon, n_quantiles).
            fcsts_quantiles_np = select_clipped_quantile_values(
                backend_qs,
                fcsts_quantiles_np,
                quantiles,
                q_min=q_min,
                q_max=q_max,
                axis=-1,
            )
        else:
            if grouped:
                # Same grouping as the quantile path, so asking for intervals
                # cannot change which series share a cross-learning batch.
                predict_kwargs["batch_size"] = self.batch_size
            fcsts = [
                model.predict(
                    batch,
                    prediction_length=h,
                    **predict_kwargs,
                )
                for batch in tqdm(dataset)
            ]
            if grouped:
                fcsts = [f_fcst for fcst in fcsts for f_fcst in fcst]  # type: ignore
            fcsts = torch.cat(fcsts)
            if isinstance(model, ChronosPipeline):
                # for t5 models, `predict` returns a tensor of shape
                # (batch_size, num_samples, prediction_length).
                # notice that the method return samples.
                # see https://github.com/amazon-science/chronos-forecasting/blob/6a9c8dadac04eb85befc935043e3e2cce914267f/src/chronos/chronos.py#L450-L537
                # also for these models, the following is how the mean is computed
                # in the `predict_quantiles` method
                # see https://github.com/amazon-science/chronos-forecasting/blob/6a9c8dadac04eb85befc935043e3e2cce914267f/src/chronos/chronos.py#L554
                fcsts_mean = fcsts.mean(dim=1)  # type: ignore
            elif isinstance(
                model, ChronosBoltPipeline | Chronos2Pipeline | Chronos3Pipeline
            ):
                # for bolt models, `predict` returns a tensor of shape
                # (batch_size, num_quantiles, prediction_length)
                # notice that in this case, the method returns the default quantiles
                # instead of samples
                # see https://github.com/amazon-science/chronos-forecasting/blob/6a9c8dadac04eb85befc935043e3e2cce914267f/src/chronos/chronos_bolt.py#L479-L563
                # for these models, the median is prefered as mean forecasts
                # as it can be seen in
                # https://github.com/amazon-science/chronos-forecasting/blob/6a9c8dadac04eb85befc935043e3e2cce914267f/src/chronos/chronos_bolt.py#L615-L616
                fcsts_mean = fcsts[:, model.quantiles.index(0.5), :]  # type: ignore
            else:
                raise ValueError(f"Unsupported model: {self.repo_id}")
            fcsts_mean_np = fcsts_mean.numpy()  # type: ignore
            fcsts_quantiles_np = None
        return fcsts_mean_np, fcsts_quantiles_np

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

            When ``finetuning_config`` was set at construction, the model is
            finetuned on ``df`` before predicting.
        """
        freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=level, quantiles=quantiles)
        if panel is None:
            panel = process_panel_from_df(df)
        dataset = self._make_timeseries_dataset(
            df,
            batch_size=self.batch_size,
            dtype=self.dtype,
            panel=panel,
        )
        fcst_df = dataset.make_future_dataframe(h=h, freq=freq)
        with self._get_model() as model:
            model = self._maybe_finetune(model, df, h, panel=panel)
            fcsts_mean_np, fcsts_quantiles_np = self._predict(
                model,
                dataset,
                h,
                quantiles=qc.quantiles,
                freq=freq,
            )
        fcst_df[self.alias] = fcsts_mean_np.reshape(-1, 1)
        if qc.quantiles is not None and fcsts_quantiles_np is not None:
            fcst_df = self._assign_quantile_forecasts(
                fcst_df,
                self.alias,
                qc.quantiles,
                fcsts_quantiles_np,
            )
            fcst_df = qc.maybe_convert_quantiles_to_level(
                fcst_df,
                models=[self.alias],
            )
        return fcst_df
