"""Experiment configuration, presets, hardware auto-scaling, and seeding."""

from __future__ import annotations

import gc
import os
import random
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BenchmarkConfig:
    """End-to-end configuration for the two-tier Visual RAG vs. Parsing benchmark."""

    preset_name: str = "fast"
    seed: int = 42

    # Open-weights models (all verified ungated on Hugging Face)
    colpali_model_id: str = "vidore/colpali-v1.3"
    colqwen_model_id: str = "vidore/colqwen2.5-v0.2"
    text_embed_model_id: str = "BAAI/bge-m3"
    generator_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    weak_generator_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    strong_generator_model_id: str = "Qwen/Qwen2.5-VL-32B-Instruct"
    judge_model_id: str = "Qwen/Qwen2.5-7B-Instruct"

    # Toggle optional heavy ablations
    run_colpali_v13: bool = True
    run_weak_gen_ablation: bool = True
    run_strong_gen_ablation: bool = False
    run_vidore_esg: bool = False

    # Tier 1: Morphik 3-PDF / 45-Q financial eval
    tier1_max_queries: int | None = None
    tier1_render_dpi: int = 150
    tier1_gen_dpi: int = 200
    tier1_k_values: tuple[int, ...] = (3, 5, 7)

    # Tier 2a: Public visual-RAG benchmarks
    vidore_datasets: tuple[str, ...] = ("vidore/economics_reports_v2",)
    vidore_max_queries: int | None = 150
    vidore_max_corpus: int | None = 250
    real_mm_rag_datasets: tuple[str, ...] = (
        "ibm-research/REAL-MM-RAG_FinSlides",
        "ibm-research/REAL-MM-RAG_FinReport",
    )
    real_mm_rag_max_queries: int | None = 80

    # Tier 2b: Synthetic stress suite
    synthetic_compact: bool = False
    multipage_k_sweep: tuple[int, ...] = (1, 3, 5, 10, 15)

    # MUVERA FDE compression parameters
    muvera_repetitions: tuple[int, ...] = (4, 8, 16)
    muvera_simhash_dims: tuple[int, ...] = (3, 4)
    muvera_rerank_top_m: int = 20

    # Retrieval & generation parameters
    default_top_k: int = 5
    max_pixels: int = 1024 * 28 * 28
    max_images_per_prompt: int = 15
    load_in_4bit: bool = False
    gen_max_new_tokens: int = 512
    judge_max_new_tokens: int = 512

    # Batch sizes (auto-tuned by adapt_config_for_hardware)
    embed_batch_size: int = 32
    visual_batch_size: int = 16
    gen_batch_size: int = 8

    # Statistics
    bootstrap_samples: int = 1000
    numeric_tolerance: float = 0.1

    # Economics (USD/hr estimate for GPU cost curves)
    gpu_hourly_usd: float = 1.65  # Typical A100/RTX 6000 cloud rate

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, BenchmarkConfig] = {
    "smoke": BenchmarkConfig(
        preset_name="smoke",
        run_colpali_v13=False,
        run_weak_gen_ablation=False,
        run_strong_gen_ablation=False,
        run_vidore_esg=False,
        tier1_max_queries=12,
        tier1_k_values=(3, 5),
        vidore_datasets=("vidore/economics_reports_v2",),
        vidore_max_queries=40,
        vidore_max_corpus=60,
        real_mm_rag_datasets=("ibm-research/REAL-MM-RAG_FinSlides",),
        real_mm_rag_max_queries=25,
        synthetic_compact=True,
        multipage_k_sweep=(1, 3, 5, 10),
        muvera_repetitions=(4, 8),
        muvera_simhash_dims=(3,),
        muvera_rerank_top_m=15,
        bootstrap_samples=200,
    ),
    "fast": BenchmarkConfig(
        preset_name="fast",
        run_colpali_v13=True,
        run_weak_gen_ablation=True,
        run_strong_gen_ablation=False,
        run_vidore_esg=False,
        tier1_max_queries=None,
        tier1_k_values=(3, 5, 7),
        vidore_datasets=("vidore/economics_reports_v2",),
        vidore_max_queries=150,
        vidore_max_corpus=250,
        real_mm_rag_datasets=(
            "ibm-research/REAL-MM-RAG_FinSlides",
            "ibm-research/REAL-MM-RAG_FinReport",
        ),
        real_mm_rag_max_queries=80,
        synthetic_compact=False,
        multipage_k_sweep=(1, 3, 5, 10, 15),
        muvera_repetitions=(4, 8, 16),
        muvera_simhash_dims=(3, 4),
        muvera_rerank_top_m=20,
        bootstrap_samples=1000,
    ),
    "deep": BenchmarkConfig(
        preset_name="deep",
        run_colpali_v13=True,
        run_weak_gen_ablation=True,
        run_strong_gen_ablation=True,
        run_vidore_esg=True,
        tier1_max_queries=None,
        tier1_k_values=(3, 5, 7),
        vidore_datasets=(
            "vidore/economics_reports_v2",
            "vidore/esg_reports_v2",
        ),
        vidore_max_queries=300,
        vidore_max_corpus=500,
        real_mm_rag_datasets=(
            "ibm-research/REAL-MM-RAG_FinSlides",
            "ibm-research/REAL-MM-RAG_FinReport",
        ),
        real_mm_rag_max_queries=150,
        synthetic_compact=False,
        multipage_k_sweep=(1, 3, 5, 10, 15),
        muvera_repetitions=(4, 8, 16, 32),
        muvera_simhash_dims=(3, 4, 5),
        muvera_rerank_top_m=30,
        bootstrap_samples=1000,
    ),
}


def get_preset_config(preset: str = "fast", **overrides: Any) -> BenchmarkConfig:
    """Return a BenchmarkConfig for 'smoke', 'fast', or 'deep' with optional overrides."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(PRESETS.keys())}.")
    cfg = PRESETS[preset]
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def detect_hardware() -> dict[str, Any]:
    """Detect GPU model, VRAM, CPU count, and recommended precision."""
    info: dict[str, Any] = {
        "has_cuda": False,
        "device_name": "CPU",
        "vram_gb": 0.0,
        "cpu_count": os.cpu_count() or 1,
        "dtype": "float32",
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            info.update(
                {
                    "has_cuda": True,
                    "device_name": props.name,
                    "vram_gb": round(vram_gb, 2),
                    "dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
                }
            )
    except ImportError:
        pass
    return info


def adapt_config_for_hardware(
    cfg: BenchmarkConfig,
    hw: dict[str, Any] | None = None,
) -> BenchmarkConfig:
    """Scale batch sizes, pixel budgets, and 4-bit quantization to available VRAM."""
    hw = hw if hw is not None else detect_hardware()
    if not hw["has_cuda"]:
        return replace(
            cfg,
            load_in_4bit=False,
            embed_batch_size=8,
            visual_batch_size=2,
            gen_batch_size=1,
            run_strong_gen_ablation=False,
        )
    vram = float(hw["vram_gb"])
    if vram >= 70.0:
        # 80 GB A100 / 96 GB RTX 6000 headroom
        return replace(
            cfg,
            load_in_4bit=False,
            max_pixels=1024 * 28 * 28,
            max_images_per_prompt=15,
            embed_batch_size=32,
            visual_batch_size=16,
            gen_batch_size=8,
        )
    if vram >= 36.0:
        return replace(
            cfg,
            load_in_4bit=False,
            max_pixels=768 * 28 * 28,
            max_images_per_prompt=15,
            embed_batch_size=24,
            visual_batch_size=8,
            gen_batch_size=4,
            run_strong_gen_ablation=False,
        )
    # 15–24 GB L4 / T4: auto 4-bit NF4 + tighter pixel budget to stay ~10–13 GB peak VRAM
    return replace(
        cfg,
        load_in_4bit=True,
        max_pixels=512 * 28 * 28,
        max_images_per_prompt=12,
        embed_batch_size=16,
        visual_batch_size=2,
        gen_batch_size=1,
        run_strong_gen_ablation=False,
    )


def release_gpu_memory(*objs: Any) -> None:
    """Unload models on passed objects and aggressively free CUDA allocator caches."""
    for obj in objs:
        if obj is None:
            continue
        unload_fn = getattr(obj, "unload", None)
        if callable(unload_fn):
            unload_fn()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
