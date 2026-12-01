# Experiments of the paper

Everything needed to regenerate the tables and figures of *What Makes a Spike Representation Sortable?*.
The scripts are the ones that produced the paper's numbers, unchanged except for paths; the method itself is the
`spikessl` package (the modules `models.py`, `spike_dataset.py`, `train.py`, `evaluate.py` and `spike_views.py`
in this folder are shims that forward to it).

## Layout

| Path | Content |
|---|---|
| `reproduce.py` | one entry per table and figure: `python reproduce.py list / show <target> / run <target>` |
| `launch/` | the exact training and evaluation queues that were run (shell scripts; GPU ids 6 and 7) |
| `scripts/` | experiment, analysis and figure scripts (`ibl/`, `baselines/`, `theory/`, `chronic/`, `arcface/`) |
| `stage_a.py`, `multisession_sim.py` | simulated recordings and the training entry used by most queues |
| `stageA/` | data, trained runs and results (not versioned; download or build, see below) |
| `external/` | external baselines (not versioned, see below) |
| `figures/` | figure output |

All commands run from this folder: `cd experiments`.

## Two ways to reproduce

1. **From the released results** (minutes, CPU): download the data release into `stageA/` (see the main README),
   then e.g. `python reproduce.py run fig:mech --from-results` regenerates a figure from the stored results, and
   `tests/test_paper_numbers.py` re-evaluates a released encoder.
2. **From scratch** (days of GPU time): build the data (`python reproduce.py run data:sim`, `data:sim-train`,
   `data:sim-full`, `data:ibl`, ...), then run a target, e.g. `python reproduce.py run tab:main`. The training
   steps are the queues in `launch/`; they assume two GPUs (ids 6 and 7) and can be edited.

`python reproduce.py list` prints every target with the paper object it produces. Main targets:

| Target | Paper | Steps |
|---|---|---|
| `tab:main` | Table 3 (comparison) | train all objectives and baselines, then `exp_fair_eval`, `exp_linear_probe`, `exp_kmeans_eval`, `loc_fixed_scale`, IBL evaluation |
| `tab:baseline_repro` | App. H | CEED and HuiduRep on their own published protocols (authors' code and checkpoints) |
| `tab:sorters` | Table 4 | SpyKING CIRCUS 2, MountainSort 5, HerdingSpikes 2 given the spike times; Kilosort 4 |
| `tab:aug_abl` | Tables 6, 14 | augmentation x objective and leave-one-out queues |
| `tab:loc`, `tab:hz`, `tab:cluster`, `tab:dims`, `tab:gap` | Tables 7-11 | location block, projector placement, k-means vs HDBSCAN, dimension, gap depth |
| `fig:mech`, `tab:predictions` | Figure 4, Table 12 | dose-response queues, free-embedding tests |
| `tab:nuisance` | noise, drift, latency | N1, N2, R1 |
| `fig:curves`, `fig:scaling`, `fig:pretrain`, `fig:calib`, `tab:chronic` | Section 8 | learning curves, scaling, pretraining, calibration, chronic implant |

## Data

* **Simulation** (SpikeInterface 0.105 generator, fixed seeds): `stage_a.py --data-only` builds the test recording
  (seed 0) and its spike cache in `stageA/drifting`; `scripts/arcface/build_sim_train.py` builds the further
  recordings (seeds 101-116). Recordings 8-15 were written to `stageA/sim_train_extra` and linked together with
  `stageA/sim_train` into `stageA/sim_train16` (one `index.json` over 16 sessions).
* **IBL**: the benchmark released with CEED (400 units, two sessions) is not redistributed. Download
  `IBL_400neuron_200spike_dataset` from the CEED authors into `external/CEED-data/` and run
  `python reproduce.py run data:ibl`. The waveform subsample of other insertions (`data:ibl-pool`) is fetched with
  the IBL ONE API (`ONE-api` in a separate environment).

## External baselines

Not included (licences differ; HuiduRep is AGPL-3.0). Clone them into `external/` with their own environments:
CEED (`external/CEED`, environment `external/ceed-venv`), HuiduRep (`external/HuiduRep`), SimSort (released
checkpoint, see `scripts/ibl/embed_simsort_ibl.py`), Kilosort 4 (`external/ks4-venv`, `kilosort==4.1.7`),
MountainSort 5 (0.5.10) and HerdingSpikes 2 (0.4.6) in the main environment (`pip install mountainsort5==0.5.10
herdingspikes==0.4.6`).
