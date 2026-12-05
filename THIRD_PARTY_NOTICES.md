# Third-party code and tools

## Included in this repository

| File | Origin | Licence |
|---|---|---|
| `src/spikessl/contrib_nc/lejepa.py` | SIGReg follows the minimal implementation of LeJEPA, [rbalestr-lab/lejepa](https://github.com/rbalestr-lab/lejepa) (Balestriero & LeCun 2025) | CC BY-NC 4.0 (this file stays under CC BY-NC 4.0, see `LICENSE`) |
| `experiments/scripts/representation_analysis.py` | numpy version of the same statistic | CC BY-NC 4.0 (see `LICENSE`) |
| `experiments/scripts/ibl/embed_simsort_ibl.py`, function `reconstruct` | verbatim copy of `utils/tool.py::reconstruct` of SimSort, [SimSortTool/SimSort-Tetrode](https://github.com/SimSortTool/SimSort-Tetrode) v1.0.0 | MIT, Copyright (c) 2026 Yimu Zhang |

SimSort licence notice (MIT): Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following
conditions: The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

## Used but not included (install separately into `experiments/external/`)

| Tool | Licence |
|---|---|
| CEED ([ankitvishnu23/CEED](https://github.com/ankitvishnu23/CEED)) | MIT |
| HuiduRep | AGPL-3.0 (called from its own folder; no code copied) |
| SimSort model and checkpoint | MIT |
| Kilosort 4 | GPL-3.0 |
| MountainSort 5, HerdingSpikes 2, SpyKING CIRCUS 2 (SpikeInterface) | see their repositories |
| International Brain Laboratory public data (the IBL benchmark released with CEED; the pretraining insertions) | CC-BY 4.0; not redistributed. Encoders trained on it are released on HuggingFace with attribution. Cite International Brain Laboratory et al., Nature 645, 177-191 (2025), doi:10.1038/s41586-025-09235-0, and International Brain Laboratory et al., eLife 13, RP100840 (2025), doi:10.7554/eLife.100840 |

The implementations of SimCLR, MoCo v3, DINO and VICReg in `src/spikessl/models.py` are our own, written from the
papers.
