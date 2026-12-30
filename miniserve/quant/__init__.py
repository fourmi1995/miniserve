"""量化模块（Phase 5）。"""

from .gptq import gptq_quantize
from .kernel import TRITON_AVAILABLE as QUANT_TRITON_AVAILABLE
from .kernel import set_triton as set_quant_triton
from .kernel import w4a16_linear, w8a16_linear
from .w4a16 import dequantize_w4a16, quantize_w4a16, unpack_int4

__all__ = [
    "gptq_quantize",
    "quantize_w4a16",
    "dequantize_w4a16",
    "unpack_int4",
    "w4a16_linear",
    "w8a16_linear",
    "set_quant_triton",
    "QUANT_TRITON_AVAILABLE",
]
