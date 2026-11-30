"""spikessl: self-supervised spike representations for spike sorting with an unknown number of neurons.

Code for "What Makes a Spike Representation Sortable? A Self-Supervised Representation for Spike Sorting".
"""
from .api import LV_VIEWS, Encoder, SpikeSet
from .extract import detect, extract

__version__ = "0.1.0"
__all__ = ["Encoder", "SpikeSet", "extract", "detect", "LV_VIEWS"]
