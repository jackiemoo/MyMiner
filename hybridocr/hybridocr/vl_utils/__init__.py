import importlib
from typing import TYPE_CHECKING

from hybridocr.vl_utils.version import __version__

__lazy_attrs__ = {
    "HybridOCRClient": (".hybridocr_client", "HybridOCRClient"),
    "HybridOCRSamplingParams": (".hybridocr_client", "HybridOCRSamplingParams"),
    "HybridOCRLogitsProcessor": (".logits_processor.vllm_v1_no_repeat_ngram", "VllmV1NoRepeatNGramLogitsProcessor"),
}

if TYPE_CHECKING:
    # Rename for future compatibility
    from .logits_processor.vllm_v1_no_repeat_ngram import (
        VllmV1NoRepeatNGramLogitsProcessor as HybridOCRLogitsProcessor,
    )
    from .hybridocr_client import HybridOCRClient, HybridOCRSamplingParams


def __getattr__(name: str):
    if name in __lazy_attrs__:
        module_name, attr_name = __lazy_attrs__[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")


__all__ = [
    "HybridOCRClient",
    "HybridOCRSamplingParams",
    "HybridOCRLogitsProcessor",
    "__version__",
]


