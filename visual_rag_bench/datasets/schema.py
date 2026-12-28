"""Unified schema for document pages, evaluation queries, and PDF rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DocumentPage:
    """Single document page with both visual image and extracted text representations."""

    doc_id: str
    page_idx: int  # 0-indexed page number within doc_id
    image_path: str
    native_text: str
    layout_text: str
    width: int
    height: int
    dpi: int = 150
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_key(self) -> tuple[str, int]:
        return (self.doc_id, self.page_idx)

    @property
    def uid(self) -> str:
        return f"{self.doc_id}::p{self.page_idx:04d}"


@dataclass
class EvalQuery:
    """Single evaluation query with optional retrieval qrels and QA ground truth."""

    query_id: str
    question: str
    answer: str
    relevant_pages: list[tuple[str, int]] = field(default_factory=list)
    slice_name: str = "general"
    scorer_type: str = "llm_judge"  # "exact_id" | "numeric" | "exhaustive_set" | "llm_judge" | "retrieval_only"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CorpusBundle:
    """Container tying together a benchmark corpus's pages and evaluation queries."""

    name: str
    pages: list[DocumentPage]
    queries: list[EvalQuery]
    pdf_paths: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def page_map(self) -> dict[tuple[str, int], DocumentPage]:
        return {p.page_key: p for p in self.pages}


def render_pdf_to_pages(
    pdf_path: str | Path,
    doc_id: str,
    out_dir: str | Path,
    dpi: int = 150,
    overwrite: bool = False,
) -> list[DocumentPage]:
    """Render every page of a PDF to PNG and extract both raw and layout-sorted text."""
    import fitz  # PyMuPDF

    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir) / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    pages: list[DocumentPage] = []
    for idx in range(len(doc)):
        page = doc[idx]
        img_path = out_dir / f"page_{idx:04d}.png"
        if overwrite or not img_path.exists():
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(img_path))
            width, height = pix.width, pix.height
        else:
            rect = page.rect
            width = int(round(rect.width * zoom))
            height = int(round(rect.height * zoom))

        native_text = page.get_text("text") or ""
        layout_text = page.get_text("text", sort=True) or ""

        pages.append(
            DocumentPage(
                doc_id=doc_id,
                page_idx=idx,
                image_path=str(img_path),
                native_text=native_text,
                layout_text=layout_text,
                width=width,
                height=height,
                dpi=dpi,
                metadata={"source_pdf": str(pdf_path), "page_count": len(doc)},
            )
        )
    doc.close()
    return pages
