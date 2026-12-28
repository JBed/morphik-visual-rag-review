"""Visual RAG vs. Document Parsing reproducible benchmark package."""

from visual_rag_bench.config import (
    PRESETS,
    BenchmarkConfig,
    adapt_config_for_hardware,
    detect_hardware,
    get_preset_config,
    release_gpu_memory,
    set_seed,
)

__all__ = [
    "PRESETS",
    "BenchmarkConfig",
    "adapt_config_for_hardware",
    "detect_hardware",
    "get_preset_config",
    "release_gpu_memory",
    "set_seed",
]

__version__ = "0.1.0"
