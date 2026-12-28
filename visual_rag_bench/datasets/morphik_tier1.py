"""Tier 1: Morphik's 3-PDF / 45-Q financial benchmark loader and forensic repo auditor."""

from __future__ import annotations

import csv
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from visual_rag_bench.datasets.schema import CorpusBundle, DocumentPage, EvalQuery, render_pdf_to_pages

MORPHIK_GDRIVE_PDFS: dict[str, str] = {
    "jpm_midyear.pdf": "1HulP1qAT0R3I_GeW28KrbRWbyab_dFAO",
    "nvidia_10q.pdf": "1e3wBSBLftkZORS85RF96GavhLJ10TowB",
    "palantir_q1_investor_presentation.pdf": "1NfEcy0RUSiVKmLJCQjMT9v_n7NndSIW7",
}

MORPHIK_RAW_BASE = (
    "https://raw.githubusercontent.com/morphik-org/morphik-core/main/evaluations/custom_eval/"
)
MORPHIK_REPO_FILES: list[str] = [
    "README.md",
    "questions_and_answers.csv",
    "morphik_eval.py",
    "openai_eval.py",
    "evaluate.py",
    "morphik_evaluation.csv",
    "openai_evaluation.csv",
]

# Published blog claims for side-by-side comparison tables
MORPHIK_BLOG_CLAIMS: dict[str, Any] = {
    "morphik_custom_eval_acc": 95.56,
    "morphik_custom_eval_correct": 43,
    "morphik_custom_eval_total": 45,
    "langchain_custom_eval_acc": 72.0,
    "other_providers_custom_eval_acc": 67.0,
    "openai_file_search_acc": 13.33,
    "openai_file_search_correct": 6,
    "openai_file_search_total": 45,
    "vidore_colpali_ndcg5": 81.3,
    "vidore_traditional_ndcg5": 67.0,
    "latency_before_ms": 3500.0,
    "latency_after_ms": 30.0,
}


def _http_download(url: str, dest: Path, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _download_gdrive_pdf(file_id: str, dest: Path, timeout: int = 60) -> Path:
    if dest.exists() and dest.stat().st_size > 1000 and dest.read_bytes()[:4] == b"%PDF":
        return dest
    for url in (
        f"https://drive.google.com/uc?export=download&id={file_id}",
        f"https://drive.google.com/uc?export=download&confirm=t&id={file_id}",
    ):
        _http_download(url, dest, timeout=timeout)
        if dest.read_bytes()[:4] == b"%PDF":
            return dest
    raise RuntimeError(f"Downloaded file {dest} is not a valid PDF (missing %PDF magic header).")


def download_morphik_assets(
    cache_dir: str | Path = "data/morphik_tier1",
    download_pdfs: bool = True,
) -> dict[str, Any]:
    """Download Morphik's repo evaluation files and (optionally) the 3 source PDFs."""
    cache_dir = Path(cache_dir)
    repo_dir = cache_dir / "repo"
    pdf_dir = cache_dir / "pdfs"
    repo_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    repo_paths: dict[str, Path] = {}
    for fname in MORPHIK_REPO_FILES:
        dest = repo_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            _http_download(MORPHIK_RAW_BASE + fname, dest, timeout=30)
        repo_paths[fname] = dest

    pdf_paths: dict[str, Path] = {}
    if download_pdfs:
        for fname, file_id in MORPHIK_GDRIVE_PDFS.items():
            dest = pdf_dir / fname
            _download_gdrive_pdf(file_id, dest, timeout=90)
            pdf_paths[Path(fname).stem] = dest

    return {"repo_files": repo_paths, "pdf_paths": pdf_paths, "cache_dir": cache_dir}


def audit_morphik_repo(
    cache_dir: str | Path = "data/morphik_tier1",
    offline_fallback: bool = True,
) -> dict[str, Any]:
    """Programmatically verify methodological issues directly from Morphik's repo files."""
    cache_dir = Path(cache_dir)
    repo_dir = cache_dir / "repo"
    try:
        download_morphik_assets(cache_dir=cache_dir, download_pdfs=False)
    except Exception as exc:
        if not (repo_dir / "morphik_evaluation.csv").exists():
            if offline_fallback:
                return {
                    "status": "offline_skipped",
                    "error": str(exc),
                    "blog_claims": MORPHIK_BLOG_CLAIMS,
                }
            raise

    def _read_text(name: str) -> str:
        p = repo_dir / name
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def _read_csv_rows(name: str) -> list[dict[str, str]]:
        p = repo_dir / name
        if not p.exists():
            return []
        with p.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    morphik_code = _read_text("morphik_eval.py")
    openai_code = _read_text("openai_eval.py")
    eval_code = _read_text("evaluate.py")
    readme_text = _read_text("README.md")

    morphik_rows = _read_csv_rows("morphik_evaluation.csv")
    openai_rows = _read_csv_rows("openai_evaluation.csv")

    m_judgments = dict(Counter(r.get("judgment", "") for r in morphik_rows))
    o_judgments = dict(Counter(r.get("judgment", "") for r in openai_rows))

    openai_error_rows = [
        {"row_idx": i, "question": r.get("question", "")[:140], "explanation": r.get("explanation", "")}
        for i, r in enumerate(openai_rows)
        if r.get("judgment") == "ERROR"
    ]

    morphik_llm_m = re.search(r'"model"\s*:\s*"([^"]+)"', morphik_code)
    openai_llm_m = re.search(r'model\s*=\s*"([^"]+)"', openai_code)
    eval_llm_m = re.search(r'model\s*=\s*"([^"]+)"', eval_code)
    eval_max_tok_m = re.search(r"max_completion_tokens\s*=\s*(\d+)", eval_code)
    k_m = re.search(r'"k"\s*:\s*(\d+)', morphik_code)
    pad_m = re.search(r'"padding"\s*:\s*(\d+)', morphik_code)

    m_correct = m_judgments.get("CORRECT", 0)
    o_correct = o_judgments.get("CORRECT", 0)
    m_total = len(morphik_rows) or 1
    o_total = len(openai_rows) or 1

    has_langchain_file = any(
        "langchain" in p.name.lower() for p in repo_dir.iterdir()
    ) if repo_dir.exists() else False

    return {
        "status": "verified",
        "blog_claims": MORPHIK_BLOG_CLAIMS,
        "morphik_eval": {
            "total": len(morphik_rows),
            "judgments": m_judgments,
            "accuracy_pct": round(100.0 * m_correct / m_total, 2),
            "generator_model": morphik_llm_m.group(1) if morphik_llm_m else "unknown",
            "retrieval_k": int(k_m.group(1)) if k_m else None,
            "retrieval_padding": int(pad_m.group(1)) if pad_m else None,
            "max_pages_per_query": (
                int(k_m.group(1)) * (1 + 2 * int(pad_m.group(1))) if (k_m and pad_m) else None
            ),
            "avg_answer_chars": round(
                sum(len(r.get("system_answer", "")) for r in morphik_rows) / m_total, 1
            ),
        },
        "openai_eval": {
            "total": len(openai_rows),
            "judgments": o_judgments,
            "accuracy_pct": round(100.0 * o_correct / o_total, 2),
            "generator_model": openai_llm_m.group(1) if openai_llm_m else "unknown",
            "readme_mentions_gpt4": "OpenAI GPT-4" in readme_text,
            "error_rows": openai_error_rows,
            "avg_answer_chars": round(
                sum(len(r.get("system_answer", "")) for r in openai_rows) / o_total, 1
            ),
        },
        "judge_script": {
            "docstring_mentions_o4_mini_high": "o4-mini-high" in eval_code,
            "actual_model": eval_llm_m.group(1) if eval_llm_m else "unknown",
            "max_completion_tokens": int(eval_max_tok_m.group(1)) if eval_max_tok_m else None,
        },
        "missing_baselines": {
            "has_langchain_baseline_in_repo": has_langchain_file,
            "repo_files_checked": sorted(p.name for p in repo_dir.iterdir()) if repo_dir.exists() else [],
        },
    }


def load_morphik_tier1(
    cache_dir: str | Path = "data/morphik_tier1",
    dpi: int = 150,
    max_queries: int | None = None,
) -> CorpusBundle:
    """Load Morphik's 3-PDF corpus and 45 TLDC financial questions as a CorpusBundle."""
    assets = download_morphik_assets(cache_dir=cache_dir, download_pdfs=True)
    rendered_dir = Path(cache_dir) / f"rendered_{dpi}dpi"

    pages: list[DocumentPage] = []
    pdf_paths_str: dict[str, str] = {}
    for doc_id, pdf_path in sorted(assets["pdf_paths"].items()):
        pdf_paths_str[doc_id] = str(pdf_path)
        pages.extend(render_pdf_to_pages(pdf_path, doc_id, rendered_dir, dpi=dpi))

    qa_csv = assets["repo_files"]["questions_and_answers.csv"]
    queries: list[EvalQuery] = []
    with qa_csv.open("r", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_queries is not None and i >= max_queries:
                break
            q_text = (row.get("question") or "").strip()
            a_text = (row.get("answer") or "").strip()
            if not q_text:
                continue
            queries.append(
                EvalQuery(
                    query_id=f"morphik_q{i:02d}",
                    question=q_text,
                    answer=a_text,
                    relevant_pages=[],  # TLDC QA set has no page-level qrels
                    slice_name="morphik_tldc_financial",
                    scorer_type="llm_judge",
                )
            )

    return CorpusBundle(
        name="tier1_morphik_tldc",
        pages=pages,
        queries=queries,
        pdf_paths=pdf_paths_str,
        metadata={"dpi": dpi, "source": "morphik-org/morphik-core/evaluations/custom_eval"},
    )
