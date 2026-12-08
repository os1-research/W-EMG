"""Weight-Space Electromyography (W-EMG): Data-free Neural Clamp Meter."""

from .adapters import ModelAdapter, load_adapter
from .static_ohmmeter import run_static_ohmmeter, run_moe_static_atlas
from .reverse_clamp import run_reverse_clamp_study
from .surgical_validation import (
    run_causal_output_verification,
    run_surgical_pruning_benchmark,
    run_moe_routing_verification,
)

__all__ = [
    "ModelAdapter",
    "load_adapter",
    "run_static_ohmmeter",
    "run_moe_static_atlas",
    "run_reverse_clamp_study",
    "run_causal_output_verification",
    "run_surgical_pruning_benchmark",
    "run_moe_routing_verification",
]
