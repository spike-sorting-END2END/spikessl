# spikessl

Self-supervised spike representations for spike sorting when the number of neurons is unknown.

Code for **"What Makes a Representation Clusterable? A Self-Supervised Representation for Spike Sorting"**
(Zihan Jin, 2026; arXiv link TODO).

The method covers the feature stage of sorting: given spike times, it maps each spike to a vector in which the
spikes of a unit form a dense region, so that density clustering (HDBSCAN) finds the units without knowing their
number. It is trained without labels on the recording to be sorted, or by calibrating a pretrained encoder on the
first 30 s of a session.

- **Encoder**: each channel is a token (temporal CNN on its waveform + Fourier code of its coordinates relative to
  the estimated neuron), a 3-layer Transformer gives the 128-d representation *h*.
- **Augmentations**: background noise and collisions from the same recording, amplitude scaling, temporal jitter,
  and two position augmentations (drift, origin jitter); larger local views (16 channels within 70 µm).
- **Objective**: VICReg on a 512-wide projector, random batches over all units.
- **Clustering**: standardised first 10 principal components of *h*, plus the drift-registered spike location at a
  fixed 5 µm scale, HDBSCAN at its default setting.

## Main results

Units recovered with K unknown (accuracy ≥ 0.8; HDBSCAN on the representation plus the spike location), means over
3-5 seeds:

| Representation | Simulation (of 100) | IBL (of 400) |
|---|---|---|
| CEED | 34.8 | 29 |
| HuiduRep | 3.8 | 3 |
| SimSort (zero-shot) | 20 | 0 |
| **Ours (VICReg-LV)** | **76.8** | **127.3** |

On the simulation, the feature and clustering stages of established sorters given the same spike times recover at
most 53 units (SpyKING CIRCUS 2). Full tables (paper Tables 5 and 6) as CSV:
[`results/main_results.csv`](results/main_results.csv), [`results/sorters.csv`](results/sorters.csv).

## Install

```bash
uv venv && uv pip install -e .          # or: pip install -e .
```
Python ≥ 3.10, PyTorch ≥ 2.1, SpikeInterface ≥ 0.105. A GPU is recommended for training (about 5 minutes for
30 epochs on 40,000 spikes on one GPU).

## Quick start

```python
import spikeinterface.full as si
import spikessl

rec = si.bandpass_filter(si.read_spikeglx("path/to/run"), 300, 6000)
spikes = spikessl.extract(rec, spikessl.detect(rec), "cache/")   # detected peaks, or your own spike times

# offline: train on the recording itself (no labels), then sort with K unknown
enc = spikessl.Encoder.train(spikes, "runs/my_recording")         # VICReg-LV, 30 epochs
labels = enc.sort(spikes)                                         # -1 = noise

# real time: calibrate a pretrained encoder on the first 30 s, then assign new spikes to the nearest centre
enc = spikessl.Encoder.load("experiments/stageA/models/vicreg_lv_pretrained_sim16_s0.pt").calibrate(spikes, "runs/calib", seconds=30)
assigner = enc.online(spikes, seconds=30)
labels = assigner.assign(enc.embed(spikes))
```

Command line:
```bash
spikessl train --recording rec_folder --out runs/x
spikessl sort  --recording rec_folder --encoder runs/x/encoder/encoder.pt --out result/
```

| Function | What it does |
|---|---|
| `spikessl.detect(rec)` | threshold detection (5 noise s.d., locally exclusive) with SpikeInterface |
| `spikessl.extract(rec, spikes, folder)` | snippets, neuron-centred coordinates, centre of mass, noise bank → `SpikeSet` |
| `Encoder.train(spikes, out)` | the paper's method without labels; `init=` starts from a pretrained encoder |
| `Encoder.calibrate(spikes, out, seconds=30)` | fine-tune a pretrained encoder on the first seconds (366 steps) |
| `Encoder.embed(spikes)` | representation *h* (N × 128) |
| `Encoder.sort(spikes, location=True)` | PCA-10 (+ location) + HDBSCAN, K unknown |
| `Encoder.online(spikes, seconds)` | nearest-centre assignment after calibration |
| `spikessl.metrics` | units recovered (accuracy ≥ 0.8), HDBSCAN default / best of 18, k-means and GMM with K given, linear probe |

Spike detection, filtering and template matching for overlapping spikes are not part of the method.

**Calibrating on the released simulation:** use the cache `experiments/stageA/drifting_full` (the full test recording,
used for the paper's calibration experiments), not `experiments/stageA/drifting`. Calibration draws background noise
only from the calibration window, so that no later data enters training, and the noise bank of `drifting` starts after
the first 30 s (`calibrate` then stops with "no noise bank entry in frames ..."). Caches written by `spikessl.extract`
sample the noise bank over the whole recording and can be calibrated directly.

## Pretrained models and data

Pretrained encoders, the spike caches of the simulated recordings and the results behind every number of the paper
are on HuggingFace: [huggingface.co/datasets/Zihan-Zoe/spikessl](https://huggingface.co/datasets/Zihan-Zoe/spikessl).
`python data/download.py` (all, about 10 GB) or `python data/download.py models sim results` fetches them into
`experiments/stageA/`. The IBL benchmark of CEED is not redistributed; see `experiments/README.md` for how to
download and convert it.

## Reproducing the paper

`experiments/` contains the scripts that produced every table and figure, the exact training queues, and
`experiments/reproduce.py` with one entry per table and figure (`python reproduce.py list`); see
`experiments/README.md`.
`tests/test_paper_numbers.py` checks that the package reproduces the paper's numbers for VICReg-LV on the simulated
test recording (54 units with K unknown, 56 at the best HDBSCAN setting, 78 with location):

```bash
python data/download.py models sim
SPIKESSL_SIM_CACHE=experiments/stageA/drifting SPIKESSL_ENCODER=experiments/stageA/models/vicreg_lv_sim_s0.pt \
  python -m pytest tests -s
```

## Citation

```bibtex
@misc{jin2026sortable,
  title  = {What Makes a Representation Clusterable? A Self-Supervised Representation for Spike Sorting},
  author = {Jin, Zihan},
  year   = {2026},
  note   = {arXiv preprint, TODO}
}
```

## License

Code: MIT, except `src/spikessl/contrib_nc/` (LeJEPA / SIGReg, CC BY-NC 4.0, derived from the official LeJEPA code), see `LICENSE` and `THIRD_PARTY_NOTICES.md`. Pretrained models and data: CC-BY-4.0, except the weights trained with LeJEPA / LocaLeJEPA (CC BY-NC 4.0).
