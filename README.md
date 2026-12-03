# desync-connect

Reusable MEG/EEG analysis and plotting pipeline accompanying:

> Kleeva, D., & Ossadtchi, A. (2026). *Desync and connect: Noninvasive MEG evidence of long-range coupling between locally desynchronized regions.* NeuroImage, 343, 122315. https://doi.org/10.1016/j.neuroimage.2026.122315

This repository provides a focused, general-purpose workflow to run time-resolved **CD-PSIICOS** source-space connectivity on arbitrary MNE-Python epoched MEG/EEG datasets and reproduce the two core analytical visualisations from the paper:

1. **Network summary (Figure 1):** distal network glass brains, local counterparts on the same cortical nodes, and baseline-normalised time courses of distal coupling, local coupling, and node source power.
2. **Rank-sweep leakage separation (Figure 2):** distal and local coupling across CD-PSIICOS projection ranks (`r = 1 .. 1000`), separation of local counterparts into **leakage-resistant** (positive rank slope) vs **leakage-driven** (negative rank slope) subpopulations, subject-level paired sign-flip statistics, local subpopulation glass brains, and subpopulation time courses.

All core CD-PSIICOS routines (`fwd.py`, `conn.py`, `inv.py`, `psiicos.py`) are imported directly from the existing [`dkleeva/CD-PSIICOS`](https://github.com/dkleeva/CD-PSIICOS) toolbox rather than duplicated here.

---

## Why ICA is bypassed by default

In the published NeuroImage (2026) revision, group temporal ICA was used on the 18 CenterOut MEG recordings to handle cross-subject latency heterogeneity and isolate recording-specific transients. Applying group temporal ICA to an arbitrary external dataset requires dataset-specific model-order selection and split-half reproducibility checks, and is undefined for single-subject or small-N datasets.

To work reliably on any external MEG/EEG dataset (from 1 recording to multi-subject, multi-session cohorts), this pipeline selects the top-`N` distal pairs directly from the subject-balanced grand-average coupling (in prestimulus SD units) inside a user-specified analysis window `--window T0 T1` (or automatically detected post-stimulus peak via `--auto-window`), or accepts an explicit list of custom pair indices (`custom_top_pairs`).

---

## Installation

Clone with the `CD-PSIICOS` submodule included:

```bash
git clone --recurse-submodules https://github.com/dkleeva/desync-connect.git
cd desync-connect
pip install -e .
```

If you already cloned without `--recurse-submodules`, initialize the submodule:

```bash
git submodule update --init --recursive
```

Alternatively, point the pipeline at an existing local clone of [`dkleeva/CD-PSIICOS`](https://github.com/dkleeva/CD-PSIICOS):

```bash
export CD_PSIICOS_DIR=/path/to/CD-PSIICOS
```

Dependencies: Python >= 3.10, `numpy`, `scipy`, `mne`, `nilearn`, `matplotlib`.

---

## Quickstart: Simulation Demo

Run the self-contained MEG simulation demo (generates 10 simulated subjects with 204-gradiometer sensor-space `mne.Epochs` on `fsaverage` `ico2`, featuring bilateral sensorimotor alpha ERD, a variance-preserving induced interhemispheric distal coupling burst in `0.3–0.5 s`, and mixed leakage-driven / leakage-resistant local subpopulations):

```bash
python scripts/run_demo.py --out-dir outputs/demo
```

This saves:
- `outputs/demo/fig1_network_summary.png` — distal network, local counterparts, and time courses
- `outputs/demo/fig2_rank_sweep.png` — rank-sweep strips, pair rank curves, paired slope test, subpopulation glass brains, and time courses
- `outputs/demo/demo_results.npz` — all intermediate arrays
- `outputs/demo/demo_summary.json` — quantitative metrics and permutation test statistics

---

## Running on Your Own MEG / EEG Data

### Command-line interface

Pass one or more MNE epoched `-epo.fif` files. If `--fwd` is omitted, a template `fsaverage` (`ico2`) forward model is constructed automatically (MNE downloads `fsaverage` once if not cached locally).

```bash
python scripts/run_on_epochs.py \
    --epochs data/sub1_ses1-epo.fif data/sub1_ses2-epo.fif \
             data/sub2_ses1-epo.fif data/sub2_ses2-epo.fif \
    --subjects sub1 sub1 sub2 sub2 \
    --picks grad \
    --fmin 8 --fmax 13 \
    --window 0.3 0.5 \
    --baseline -0.5 0.0 \
    --crop -0.5 3.5 \
    --out-dir outputs/my_study
```

Key options:
- `--subjects`: group multiple sessions belonging to the same participant so SEM and paired sign-flip permutations operate at the **subject level** (sessions of the same subject always flip together).
- `--fwd`: optional custom MNE forward solution (`-fwd.fif`).
- `--picks`: channel subset (`grad`, `mag`, `meg`, `eeg`).
- `--auto-window`: automatically centre a 0.2 s window on the post-stimulus distal coupling peak instead of fixing `--window`.
- `--top-n`: number of top distal pairs (default `30`).
- `--ref-rank`: reference CD-PSIICOS projection rank (default `300`).
- `--ranks`: list of projection ranks for the rank sweep (default `1 5 10 20 50 100 200 300 400 500 600 750 1000`, automatically clamped to available leakage basis size).

### Python API

```python
import mne
from desync_connect import (
    PipelineConfig,
    plot_network_summary,
    plot_rank_sweep,
    run_pipeline,
)

epochs_list = [mne.read_epochs(p, preload=True) for p in epoch_paths]
subject_ids = ["S1", "S1", "S2", "S2", "S3", "S3"]

cfg = PipelineConfig(
    fmin=8.0,
    fmax=13.0,
    analysis_window=(0.3, 0.5),
    baseline_window=(-0.5, 0.0),
    crop_window=(-0.5, 3.5),
    picks="grad",
    top_n_distal=30,
    ref_rank=300,
)

result = run_pipeline(
    epochs_list=epochs_list,
    fwd=None,  # or pass your own mne.Forward
    subject_ids=subject_ids,
    config=cfg,
)

result.save("outputs/my_study")
plot_network_summary(result, save_path="outputs/my_study/fig1_network_summary.png")
plot_rank_sweep(result, save_path="outputs/my_study/fig2_rank_sweep.png")
```

---

## Repository Layout

```
desync-connect/
├── external/CD-PSIICOS/        # Git submodule -> https://github.com/dkleeva/CD-PSIICOS
├── src/desync_connect/
│   ├── cd_psiicos_bridge.py    # Imports fwd, conn, inv, psiicos from dkleeva/CD-PSIICOS
│   ├── forward_utils.py        # Template fsaverage forward, MNI coordinates, epoch preprocessing
│   ├── pipeline.py             # ICA-free CD-PSIICOS pipeline, rank sweep, permutation statistics
│   ├── plotting.py             # Publication-style Figure 1 and Figure 2 generators
│   ├── simulation.py           # Realistic multi-subject MEG simulation
│   └── cli.py                  # CLI entry point for demo
└── scripts/
    ├── run_demo.py             # End-to-end simulation demo
    └── run_on_epochs.py        # CLI runner for custom MNE -epo.fif datasets
```

---

## Citations

If you use this pipeline, please cite both papers:

1. Kleeva, D., & Ossadtchi, A. (2026). Desync and connect: Noninvasive MEG evidence of long-range coupling between locally desynchronized regions. *NeuroImage*, 343, 122315. https://doi.org/10.1016/j.neuroimage.2026.122315
2. Kleeva, D., & Ossadtchi, A. (2025). Context-dependent PSIICOS: A novel framework for functional connectivity estimation accounting for task-related power leakage. *NeuroImage*, 316, 121268. https://doi.org/10.1016/j.neuroimage.2025.121268

## License

MIT License (see [LICENSE](LICENSE)).
