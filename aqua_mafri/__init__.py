"""Aqua-MAFRI: a matched-filter acoustic feeding response index.

Reference implementation for Ettlinger-Levy et al., "Optimized aquaculture feeding
through matched-filter audio signal processing and machine learning",
Computers and Electronics in Agriculture 243 (2026) 111412.
"""

from .config import load_config
from .preprocessing import high_pass_filter, preprocess, spectral_gate
from .matched_filter import block_average, load_template, matched_filter
from .intensity import sliding_window_count

__all__ = [
    "load_config",
    "spectral_gate",
    "high_pass_filter",
    "preprocess",
    "load_template",
    "matched_filter",
    "block_average",
    "sliding_window_count",
]

__version__ = "1.0.0"
