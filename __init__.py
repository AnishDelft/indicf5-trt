"""
IndicF5 TensorRT Optimization Pipeline

This package provides TensorRT-optimized inference for the IndicF5 model.
"""

from .trt_vocoder import TRTVocoder
from .full_pipeline import OptimizedIndicF5Pipeline

__version__ = "1.0.0"
__all__ = ["TRTVocoder", "OptimizedIndicF5Pipeline"]
