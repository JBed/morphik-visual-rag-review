"""Two-tier benchmark dataset loaders and synthetic diagnostic PDF generator."""

from visual_rag_bench.datasets.morphik_tier1 import (
    audit_morphik_repo,
    download_morphik_assets,
    load_morphik_tier1,
)
from visual_rag_bench.datasets.public_tier2 import (
    load_real_mm_rag,
    load_vidore_v2,
)
from visual_rag_bench.datasets.schema import (
    CorpusBundle,
    DocumentPage,
    EvalQuery,
    render_pdf_to_pages,
)
from visual_rag_bench.datasets.synthetic_stress import generate_synthetic_stress_suite

__all__ = [
    "CorpusBundle",
    "DocumentPage",
    "EvalQuery",
    "audit_morphik_repo",
    "download_morphik_assets",
    "generate_synthetic_stress_suite",
    "load_morphik_tier1",
    "load_real_mm_rag",
    "load_vidore_v2",
    "render_pdf_to_pages",
]
