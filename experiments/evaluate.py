"""Compatibility shim: the experiment scripts import `evaluate`; the code lives in the spikessl package (spikessl.evaluate)."""
import sys

import spikessl.evaluate as _m

sys.modules[__name__] = _m
