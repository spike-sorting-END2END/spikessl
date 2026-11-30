"""
Download the data release of the paper from HuggingFace into experiments/stageA/ (the layout the experiment
scripts expect).

    python data/download.py                    # everything (about 10 GB)
    python data/download.py models results     # only some folders: models, runs, sim, eval, results

Needs `pip install huggingface_hub`. The IBL benchmark is not part of the release: download
IBL_400neuron_200spike_dataset from the CEED authors into experiments/external/CEED-data/ and run
`python experiments/reproduce.py run data:ibl`.
"""
import os
import sys
from pathlib import Path

REPO = "Zihan-Zoe/spikessl"
ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "experiments" / "stageA"
FOLDERS = ["models", "runs", "runs_nc", "sim", "eval", "results"]   # runs_nc: LeJEPA runs, CC BY-NC 4.0
# released folder -> place in stageA/ (sim caches and the evaluation spikes sit at the stageA top level / raw/)
PLACE = {"sim": "", "eval": "raw", "results": "analysis", "runs": "", "runs_nc": "", "models": "models"}


def main(which):
    from huggingface_hub import snapshot_download
    which = which or FOLDERS
    local = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{w}/*" for w in which] + ["README.md"],
                                   local_dir=ROOT / "data" / "hf"))
    STAGE.mkdir(parents=True, exist_ok=True)
    for w in which:
        src = local / w
        for item in src.iterdir():                      # link every released item into stageA/
            if w in ("runs", "runs_nc"):                # run groups: link each run into stageA/<group>/
                for run in item.iterdir():
                    dst = STAGE / item.name / run.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        dst.symlink_to(run.resolve())
                continue
            dst = STAGE / PLACE[w] / item.name if PLACE[w] else STAGE / item.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(item.resolve())
    s16 = STAGE / "sim_train16"                         # sim_train16 = links to the sessions of sim_train(_extra)
    if (s16 / "sessions.txt").exists():
        for line in (s16 / "sessions.txt").read_text().split("\n"):
            if "->" in line:
                name, target = (x.strip() for x in line.split("->"))
                if not (s16 / name).exists():
                    os.symlink(target, s16 / name)
    print("data in", STAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
