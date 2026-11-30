"""Compatibility shim: the experiment scripts import `train`; the code lives in the spikessl package (spikessl.train)."""
import sys

import spikessl.train as _m

sys.modules[__name__] = _m
