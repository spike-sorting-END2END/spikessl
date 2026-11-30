"""Compatibility shim: the experiment scripts import `spike_views`; the code lives in the spikessl package (spikessl.views)."""
import sys

import spikessl.views as _m

sys.modules[__name__] = _m
