"""nomos: Zero-tuning causal gene regulatory network inference at atlas scale."""

from .api import GRNResult, Nomos, fit

fit_grn = fit

__all__ = ["Nomos", "GRNResult", "fit", "fit_grn"]
__version__ = "2.5.0"
