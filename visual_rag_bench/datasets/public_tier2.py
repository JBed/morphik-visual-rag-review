"""Tier 2a: Public visual-RAG benchmarks (ViDoRe v2 & IBM REAL-MM-RAG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visual_rag_bench.datasets.schema import CorpusBundle, DocumentPage, EvalQuery


def _save_pil_image(img: Any, dest: Path) -> tuple[int, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if not dest.exists():
        img.save(str(dest), format="PNG")
    return img.size


def load_vidore_v2(
    dataset_id: str = "vidore/economics_reports_v2",
    cache_dir: str | Path = "data/public_tier2",
    max_queries: int | None = 150,
    max_corpus: int | None = 250,
) -> CorpusBundle:
    """Load a ViDoRe v2 dataset with proper corpus / queries / qrels splits."""
    from datasets import load_dataset

    slug = dataset_id.replace("/", "__")
    img_dir = Path(cache_dir) / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    queries_ds = load_dataset(dataset_id, "queries", split="test")
    qrels_ds = load_dataset(dataset_id, "qrels", split="test")
    corpus_ds = load_dataset(dataset_id, "corpus", split="test")

    # Select English queries if language column is present
    q_rows: list[dict[str, Any]] = []
    for row in queries_ds:
        lang = str(row.get("language", "english")).lower()
        if "lang" in row or "language" in row:
            if not (lang.startswith("en") or lang == "english"):
                continue
        q_rows.append(dict(row))
        if max_queries is not None and len(q_rows) >= max_queries:
            break

    keep_qids = {str(r["query-id"]) for r in q_rows}
    qrels_by_qid: dict[str, list[tuple[str, int]]] = {}
    needed_cids: set[str] = set()
    for row in qrels_ds:
        qid = str(row["query-id"])
        if qid not in keep_qids:
            continue
        score = float(row.get("score", 1))
        if score <= 0:
            continue
        cid = str(row["corpus-id"])
        qrels_by_qid.setdefault(qid, []).append((cid, 0))
        needed_cids.add(cid)

    # Keep all needed corpus pages first, then fill up to max_corpus with distractors
    selected_corpus: list[dict[str, Any]] = []
    distractors: list[dict[str, Any]] = []
    for row in corpus_ds:
        cid = str(row["corpus-id"])
        if cid in needed_cids:
            selected_corpus.append(dict(row))
        elif max_corpus is None or len(selected_corpus) + len(distractors) < max_corpus:
            distractors.append(dict(row))

    if max_corpus is not None:
        remaining = max(0, max_corpus - len(selected_corpus))
        selected_corpus.extend(distractors[:remaining])
    else:
        selected_corpus.extend(distractors)

    pages: list[DocumentPage] = []
    for i, row in enumerate(selected_corpus):
        cid = str(row["corpus-id"])
        img = row["image"]
        dest = img_dir / f"{i:04d}_{cid.replace('/', '_')}.png"
        w, h = _save_pil_image(img, dest)
        text = str(row.get("text") or "")
        pages.append(
            DocumentPage(
                doc_id=cid,
                page_idx=0,
                image_path=str(dest),
                native_text=text,
                layout_text=text,
                width=w,
                height=h,
                dpi=150,
                metadata={"dataset": dataset_id, "source_doc_id": str(row.get("doc-id", cid))},
            )
        )

    valid_cids = {p.doc_id for p in pages}
    queries: list[EvalQuery] = []
    for r in q_rows:
        qid = str(r["query-id"])
        rels = [(cid, idx) for (cid, idx) in qrels_by_qid.get(qid, []) if cid in valid_cids]
        if not rels:
            continue
        queries.append(
            EvalQuery(
                query_id=f"{slug}::{qid}",
                question=str(r["query"]),
                answer="",
                relevant_pages=rels,
                slice_name=slug,
                scorer_type="retrieval_only",
            )
        )

    return CorpusBundle(
        name=slug,
        pages=pages,
        queries=queries,
        metadata={"dataset_id": dataset_id, "has_native_text": any(p.native_text for p in pages)},
    )


def load_real_mm_rag(
    dataset_id: str = "ibm-research/REAL-MM-RAG_FinSlides",
    cache_dir: str | Path = "data/public_tier2",
    max_queries: int | None = 80,
) -> CorpusBundle:
    """Load an IBM REAL-MM-RAG dataset providing images, realistic queries, and answers."""
    from datasets import load_dataset

    slug = dataset_id.replace("/", "__")
    img_dir = Path(cache_dir) / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_id, split="test")

    pages_by_doc: dict[str, DocumentPage] = {}
    queries: list[EvalQuery] = []

    for i, row in enumerate(ds):
        if max_queries is not None and i >= max_queries:
            break
        filename = str(row.get("image_filename") or f"page_{i:04d}.png")
        doc_id = Path(filename).stem
        if doc_id not in pages_by_doc:
            dest = img_dir / f"{doc_id.replace('/', '_')}.png"
            w, h = _save_pil_image(row["image"], dest)
            pages_by_doc[doc_id] = DocumentPage(
                doc_id=doc_id,
                page_idx=0,
                image_path=str(dest),
                native_text="",
                layout_text="",
                width=w,
                height=h,
                dpi=150,
                metadata={"dataset": dataset_id, "image_filename": filename},
            )

        q_id = str(row.get("id", i))
        queries.append(
            EvalQuery(
                query_id=f"{slug}::{q_id}",
                question=str(row["query"]),
                answer=str(row.get("answer") or ""),
                relevant_pages=[(doc_id, 0)],
                slice_name=slug,
                scorer_type="llm_judge",
                metadata={
                    "rephrase_level_1": row.get("rephrase_level_1"),
                    "rephrase_level_2": row.get("rephrase_level_2"),
                    "rephrase_level_3": row.get("rephrase_level_3"),
                },
            )
        )

    return CorpusBundle(
        name=slug,
        pages=list(pages_by_doc.values()),
        queries=queries,
        metadata={"dataset_id": dataset_id, "has_native_text": False},
    )
