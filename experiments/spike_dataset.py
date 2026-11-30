"""Compatibility shim: the experiment scripts import `spike_dataset`; the code lives in the spikessl package (spikessl.data)."""
import sys

import spikessl.data as _m

sys.modules[__name__] = _m
