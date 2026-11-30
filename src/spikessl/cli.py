"""Command line: spikessl sort / spikessl train.

  spikessl sort  --recording REC --encoder model.pt --out result/ [--calibrate-seconds 30]
  spikessl train --recording REC --out runs/x [--epochs 30]

REC is any recording SpikeInterface can load with spikeinterface.load (a saved folder or a .json/.pkl description);
it should already be filtered. Spikes are detected with a 5-noise-s.d. locally exclusive threshold.
"""
import argparse
from pathlib import Path

import numpy as np


def _spikes(args):
    import spikeinterface as si
    import spikessl
    rec = si.load(args.recording)
    out = Path(args.out)
    return spikessl.extract(rec, spikessl.detect(rec), out / "cache", max_spikes=args.max_spikes)


def main(argv=None):
    import spikessl
    ap = argparse.ArgumentParser(prog="spikessl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sort", "train"):
        p = sub.add_parser(name)
        p.add_argument("--recording", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--max-spikes", type=int, default=None)
    sub.choices["sort"].add_argument("--encoder", required=True, help="trained or pretrained encoder.pt")
    sub.choices["sort"].add_argument("--calibrate-seconds", type=float, default=0,
                                     help="fine-tune the encoder on the first seconds first (paper: 30)")
    sub.choices["sort"].add_argument("--no-location", action="store_true")
    sub.choices["train"].add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(argv)
    spikes = _spikes(a)
    out = Path(a.out)
    if a.cmd == "train":
        spikessl.Encoder.train(spikes, out / "encoder", epochs=a.epochs)
        print("encoder:", out / "encoder" / "encoder.pt")
        return
    enc = spikessl.Encoder.load(a.encoder)
    if a.calibrate_seconds:
        enc = enc.calibrate(spikes, out / "calibration", seconds=a.calibrate_seconds)
    labels = enc.sort(spikes, location=not a.no_location)
    np.save(out / "spike_frames.npy", spikes.frames)
    np.save(out / "spike_labels.npy", labels)
    print(f"{len(labels)} spikes, {len(np.unique(labels[labels >= 0]))} units -> {out}/spike_labels.npy")


if __name__ == "__main__":
    main()
