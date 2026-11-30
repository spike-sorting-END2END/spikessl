"""Compatibility shim: the experiment scripts import `models`; the code lives in the spikessl package (spikessl.models)."""
import sys

import spikessl.models as _m

sys.modules[__name__] = _m
