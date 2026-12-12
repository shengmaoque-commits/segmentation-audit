"""Confusion-matrix based segmentation evaluation."""
from .metrics import confusion_matrix, summarize

__version__ = "0.3.0"
__all__ = ["confusion_matrix", "summarize"]
