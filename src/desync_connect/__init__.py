"""desync-connect: CD-PSIICOS time-resolved connectivity and rank-sweep analysis."""

from .cd_psiicos_bridge import (
    apply_psiicos_projection,
    compute_sensor_cs_safe,
    load_cd_psiicos,
    locate_cd_psiicos_src,
    make_psiicos_projector,
    power_map_mne_both,
    prepare_fwd_2d,
    scan_fast,
)
from .forward_utils import (
    build_fsaverage_forward,
    extract_source_coords,
    make_synthetic_meg_info,
    preprocess_epochs,
    reduce_sensor_space,
)
from .pipeline import (
    DEFAULT_RANKS,
    PipelineConfig,
    PipelineResult,
    SubpopulationStats,
    run_pipeline,
)
from .plotting import plot_network_summary, plot_rank_sweep
from .simulation import SimulationOutput, simulate_desync_meg_dataset

__all__ = [
    "DEFAULT_RANKS",
    "PipelineConfig",
    "PipelineResult",
    "SubpopulationStats",
    "SimulationOutput",
    "apply_psiicos_projection",
    "build_fsaverage_forward",
    "compute_sensor_cs_safe",
    "extract_source_coords",
    "load_cd_psiicos",
    "locate_cd_psiicos_src",
    "make_psiicos_projector",
    "make_synthetic_meg_info",
    "plot_network_summary",
    "plot_rank_sweep",
    "power_map_mne_both",
    "prepare_fwd_2d",
    "preprocess_epochs",
    "reduce_sensor_space",
    "run_pipeline",
    "scan_fast",
    "simulate_desync_meg_dataset",
]
