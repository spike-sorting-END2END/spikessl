"""
One entry point per table and figure of the paper.

    python reproduce.py list                 # every target and what it runs
    python reproduce.py show tab:main        # print the commands of one target
    python reproduce.py run  fig:mech        # run them (from this folder)
    python reproduce.py run  fig:mech --from-results   # only the analysis / figure step, on released results

Working directory: this folder (experiments/). Data, runs and results live in stageA/ (download the released
data there, or build it with the `data:*` targets); external baselines in external/ (see README.md).

Each target lists, in order, the steps that produced the paper's numbers:
  train  launch scripts in launch/ (the exact queues that were run; they use GPUs 6 and 7 and take hours)
  eval   analysis scripts that read the trained runs and write stageA/analysis/*.json
  figure scripts that read those JSON files and write figures/
With --from-results only the figure/eval steps marked as cheap are run, which needs the released results only.
"""
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = f"{sys.executable} -u"

# target -> (paper object, description, [(kind, command), ...]); kind: train | eval | figure ("figure" and
# eval steps whose command ends with "# cheap" run with --from-results)
T = {
    # ------------------------------------------------------------------ data
    "data:sim": ("Sec. 4 Data", "simulated test recording (600 s, 100 units, +-20 um drift) and its spike cache",
                 [("data", f"{PY} stage_a.py --root stageA --data-only")]),
    "data:sim-train": ("Sec. 4, 8", "further simulated recordings with other seeds (joint training, pretraining, "
                       "scaling); recordings 8-15 form stageA/sim_train_extra, linked with sim_train into "
                       "stageA/sim_train16 (see README)",
                       [("data", f"{PY} scripts/arcface/build_sim_train.py 0 1 2 3 4 5 6 7"),
                        ("data", f"{PY} scripts/arcface/build_sim_train.py --index")]),
    "data:sim-full": ("Sec. 8.3", "test recording without the 500-spike cap (calibration)",
                      [("data", f"{PY} scripts/exp_calibration.py build")]),
    "data:ibl": ("Sec. 4 Data", "IBL benchmark of CEED converted to the spike-cache format (download it first)",
                 [("data", f"{PY} scripts/ibl/build_ibl_cache.py")]),
    "data:ibl-pool": ("Sec. 8.2", "IBL waveform subsample of other insertions (pretraining sources)",
                      [("data", f"{PY} scripts/ibl/build_ibl_pool.py")]),
    "data:chronic": ("Sec. 8.5", "simulated chronic implant (days 0-14, three turnover rates)",
                     [("data", "bash launch/chronic/build.sh")]),
    "data:baselines": ("Sec. 4", "raw recording and CEED-format export for the external baselines",
                       [("data", f"{PY} scripts/baselines/build_raw_drifting.py"),
                        ("data", f"{PY} scripts/baselines/export_ceed_format.py")]),
    # ------------------------------------------------------------------ main text
    "tab:main": ("Table 3", "comparison with published representations and objectives (simulation and IBL)",
                 [("train", "bash launch/retrain/run_all.sh"), ("train", "bash launch/retrain/run_aug2x2.sh"),
                  ("train", "bash launch/retrain/queue_external.sh"), ("train", "bash launch/ibl/run_train1.sh"),
                  ("train", "bash launch/lejepa_ibl/run.sh"), ("train", "bash launch/ibl_default_views/run.sh"),
                  ("eval", f"{PY} scripts/exp_fair_eval.py"), ("eval", f"{PY} scripts/exp_linear_probe.py"),
                  ("eval", f"{PY} scripts/exp_kmeans_eval.py"), ("eval", f"{PY} scripts/loc_fixed_scale.py"),
                  ("eval", f"{PY} scripts/baselines/sim_baselines_extra.py"),
                  ("eval", f"{PY} scripts/ibl/embed_baselines_ibl.py"), ("eval", f"{PY} scripts/ibl/embed_simsort_ibl.py"),
                  ("eval", f"{PY} scripts/ibl/eval_ibl.py"), ("eval", f"{PY} scripts/ibl/ibl_kmeans.py")]),
    "tab:baseline_repro": ("App. H", "CEED and HuiduRep on their own published protocols (IBL, 10-15 units, K given), "
                           "with the authors' code and released checkpoints; writes stageA/baselines/*_repro.json",
                           [("eval", "external/ceed-venv/bin/python scripts/baselines/ceed_repro.py"),
                            ("eval", f"{PY} scripts/baselines/huidurep_repro.py --units 10 15")]),
    "tab:sorters": ("Tables 4, 25", "feature and clustering stages of established sorters, given the spike times",
                    [("eval", f"{PY} scripts/baselines/sorters_given_times.py ms5"),
                     ("eval", f"{PY} scripts/baselines/sorters_given_times.py sc2"),
                     ("eval", f"{PY} scripts/baselines/sorters_given_times.py hs2"),
                     ("eval", f"{PY} scripts/baselines/sorters_given_times.py hs2reg"),
                     ("eval", "external/ks4-venv/bin/python scripts/baselines/run_kilosort4.py"),
                     ("eval", f"{PY} scripts/precision_recall.py")]),
    "fig:teaser": ("Figures 1, 3", "pipeline overview and decodable-vs-clusterable example",
                   [("figure", f"{PY} scripts/fig_intro.py  # cheap")]),
    "fig:aug": ("Figure 2", "one spike under each augmentation", [("figure", f"{PY} scripts/fig_aug.py  # cheap")]),
    "tab:aug_abl": ("Tables 6, 14", "coordinates x position augmentation; removing one waveform augmentation",
                    [("train", "bash launch/augx/run_augx.sh"), ("train", "bash launch/augnc/run_augnc.sh"),
                     ("eval", f"{PY} scripts/exp_fair_eval.py")]),
    "tab:loc": ("Table 7", "embedding, location and both", [("eval", f"{PY} scripts/loc_only.py"),
                                                             ("eval", f"{PY} scripts/loc_fixed_scale.py")]),
    "tab:hz": ("Table 8", "where the loss terms act (h or z)", [("train", "bash launch/hz/run_hz.sh")]),
    "tab:cluster": ("Table 9", "k-means vs HDBSCAN and unit geometry",
                    [("eval", f"{PY} scripts/exp_kmeans_eval.py"), ("eval", f"{PY} scripts/exp_fair_eval.py")]),
    "tab:dims": ("Table 10", "dimension before clustering", [("eval", f"{PY} scripts/exp_pca_dims.py")]),
    "fig:mech": ("Figure 4", "dose-response of the anti-collapse term (tau, lambda, units per batch)",
                 [("train", "bash launch/mech/run.sh"), ("train", "bash launch/lam/run_lam.sh"),
                  ("train", "bash launch/lowk/run_lowk.sh"),
                  ("figure", f"{PY} scripts/fig_results.py mech  # cheap")]),
    "fig:constraint": ("Figures 5, 13", "constraint sketch and t-SNE across tau and lambda",
                       [("figure", f"{PY} scripts/fig_constraint.py  # cheap")]),
    "tab:gap": ("Figure 6, Table 13", "density gaps between neighbouring units (30 and 270 epochs)",
                [("train", "bash launch/curves_e270/run.sh"), ("eval", f"{PY} scripts/exp_gap_depth.py  # cheap"),
                 ("eval", f"{PY} scripts/exp_gap_profile.py"), ("figure", f"{PY} scripts/exp_gap_profile.py plot figures/figS_gap.pdf  # cheap")]),
    "tab:predictions": ("Table 12 and App. F", "predictions on free embeddings and spikes",
                        [("eval", f"{PY} scripts/theory/synthetic_free.py"), ("train", "bash launch/x4ctl/run.sh"),
                         ("eval", f"{PY} scripts/theory/dino_by_rate.py")]),
    "tab:nuisance": ("Tables 14-16, latency", "noise and drift at test time (N1, N2), real-time latency (R1)",
                     [("eval", "bash launch/nuisance/run.sh")]),
    "fig:curves": ("Figures 7, MoCo", "learning curves, every budget a separate run (3-270 epochs)",
                   [("train", "bash launch/curves/run.sh"), ("train", "bash launch/curves_e270/run.sh"),
                    ("train", "bash launch/e90/run_e90.sh"),
                    ("figure", f"{PY} scripts/fig_extended.py curves  # cheap")]),
    "fig:scaling": ("Figure 6", "training length, width, data and units vs spikes",
                    [("train", "bash launch/scaling/run_scaling.sh"), ("train", "bash launch/scaling_G/run.sh"),
                     ("train", "bash launch/scaling_B2/run.sh"), ("train", "bash launch/scaling_U/run.sh"),
                     ("figure", f"{PY} scripts/fig_extended.py scaling  # cheap")]),
    "fig:pretrain": ("Figure 8, Table hou", "what to pretrain on; held-out units; cross-mouse split",
                     [("train", "bash launch/exp2/run.sh"), ("train", "bash launch/ibl_ft/run.sh"),
                      ("train", "bash launch/hou/run_hou.sh"), ("train", "bash launch/fill/run.sh"),
                      ("train", "bash launch/xmouse/run.sh"),
                      ("figure", f"{PY} scripts/fig_extended.py exp2  # cheap")]),
    "fig:calib": ("Figure 9", "calibration on the first seconds and online assignment",
                  [("train", "bash launch/calib/run.sh"), ("train", "bash launch/calib_from60/run.sh"),
                   ("figure", f"{PY} scripts/fig_extended.py calib  # cheap")]),
    "tab:chronic": ("Table chronic", "simulated chronic implant", [("train", "bash launch/chronic_e3/run.sh")]),
    # ------------------------------------------------------------------ appendix
    "tab:nat": ("App. H", "Noise As Targets", [("train", "bash launch/nat/run_nat.sh"),
                                                ("train", "bash launch/nat/run_nat_sup.sh")]),
    "tab:sl": ("App. H", "joint supervised + self-supervised training and transfer",
               [("train", "bash launch/arcface/run_queue.sh"), ("train", "bash launch/arcface/run_queue5.sh"),
                ("train", "bash launch/arcface/run_queue8.sh")]),
    "tab:e90": ("App. H", "90-epoch versions of the main objectives", [("train", "bash launch/e90/run_e90.sh")]),
    "tab:snr": ("App. H", "why IBL is hard (template SNR)", [("eval", f"{PY} scripts/ibl/snr_breakdown.py")]),
}


def cmds(target, from_results=False):
    steps = T[target][2]
    return [c for k, c in steps if not from_results or c.endswith("# cheap")]


def main(argv):
    if not argv or argv[0] == "list":
        for k, (obj, desc, steps) in T.items():
            kinds = "+".join(dict.fromkeys(s[0] for s in steps))
            print(f"{k:16s} {obj:22s} {kinds:18s} {desc}")
        return
    action, target = argv[0], argv[1]
    if target not in T:
        sys.exit(f"unknown target {target}; see `python reproduce.py list`")
    todo = cmds(target, "--from-results" in argv)
    for c in todo:
        print("$", c)
        if action == "run":
            r = subprocess.run(c.split("  #")[0], shell=True, cwd=HERE)
            if r.returncode:
                sys.exit(r.returncode)


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    main(sys.argv[1:])
