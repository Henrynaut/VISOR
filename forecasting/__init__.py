"""Standalone inference API. The simulator can import it without loading PyTorch."""

from .predictor import VISORPredictor

__all__ = ["VISORPredictor"]
