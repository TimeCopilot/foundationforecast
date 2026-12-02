import sys

from ._foundation_forecast import FoundationForecast
from .core.conformal import ConformalIntervals, ConformalMethod
from .core.conformal_aci import ACI
from .core.conformal_pid import PID
from .core.model_weight_cache import set_max_cached_models
from .models import (
    ChakraTS,
    ChakraTSOS,
    Chronos,
    ChronosFinetuningConfig,
    CIProto,
    Kumo,
    Moirai,
    Simons,
    Tabby,
    TimeGPT,
    TimeGPTFinetuningConfig,
    TimesFM,
    Timestral,
    Toto,
)

__all__ = [
    "ACI",
    "ConformalIntervals",
    "ConformalMethod",
    "PID",
    "FoundationForecast",
    "set_max_cached_models",
    "ChakraTS",
    "ChakraTSOS",
    "Chronos",
    "ChronosFinetuningConfig",
    "CIProto",
    "Kumo",
    "Moirai",
    "Simons",
    "Tabby",
    "TimeGPT",
    "TimeGPTFinetuningConfig",
    "TimesFM",
    "Timestral",
    "Toto",
]

if sys.version_info >= (3, 11):
    from .models import TiRex as TiRex

    __all__.append("TiRex")

if (3, 11) <= sys.version_info < (3, 14):
    from .models import T0 as T0
    from .models import FlowState as FlowState
    from .models import PatchTSTFM as PatchTSTFM

    __all__.extend(["FlowState", "PatchTSTFM", "T0"])

if sys.version_info >= (3, 12):
    from .models import TimeH2O as TimeH2O

    __all__.append("TimeH2O")

if sys.version_info < (3, 13):
    from .models import Sundial as Sundial
    from .models import TabPFN as TabPFN

    __all__.extend(["Sundial", "TabPFN"])
