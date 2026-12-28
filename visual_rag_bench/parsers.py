"""Document parsing strategies P0–P3 with timing and caching."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visual_rag_bench.datasets.schema import DocumentPage


@dataclass
class ParsedChunk:
    """Text chunk produced by a parsing strategy."""

    doc_id: str
    page_idx: int
    chunk_idx: int
    text: str
    parser_name: str


@dataclass
class ParseOutput:
    """All parsed chunks and ingestion timing metadata for a corpus."""

    parser_name: str
    chunks: list[ParsedChunk]
    page_texts: dict[tuple[str, int], str]
    ingest_seconds: float
    generated_tokens: int = 0

    @property
    def seconds_per_page(self) -> float:
        return self.ingest_seconds / max(len(self.page_texts), 1)


def parse_p0_naive(
    pages: list[DocumentPage],
    chunk_size: int = 700,
    overlap: int = 100,
) -> ParseOutput:
    """P0: Raw PyMuPDF text + naive sliding-window chunking (Morphik's strawman)."""
    t0 = time.perf_counter()
    chunks: list[ParsedChunk] = []
    page_texts: dict[tuple[str, int], str] = {}
    step = max(chunk_size - overlap, 1)

    for page in pages:
        raw = (page.native_text or "").strip()
        page_texts[page.page_key] = raw
        if not raw:
            chunks.append(ParsedChunk(page.doc_id, page.page_idx, 0, "", "P0_naive"))
            continue
        c_idx = 0
        for start in range(0, len(raw), step):
            seg = raw[start : start + chunk_size].strip()
            if seg:
                chunks.append(ParsedChunk(page.doc_id, page.page_idx, c_idx, seg, "P0_naive"))
                c_idx += 1
            if start + chunk_size >= len(raw):
                break

    elapsed = time.perf_counter() - t0
    return ParseOutput("P0_naive", chunks, page_texts, elapsed)


def parse_p1_layout(pages: list[DocumentPage]) -> ParseOutput:
    """P1: Page-aligned layout-sorted PyMuPDF text (preserves reading order per page)."""
    t0 = time.perf_counter()
    chunks: list[ParsedChunk] = []
    page_texts: dict[tuple[str, int], str] = {}

    for page in pages:
        txt = (page.layout_text or page.native_text or "").strip()
        page_texts[page.page_key] = txt
        chunks.append(ParsedChunk(page.doc_id, page.page_idx, 0, txt, "P1_layout"))

    elapsed = time.perf_counter() - t0
    return ParseOutput("P1_layout", chunks, page_texts, elapsed)


def _table_rows_to_markdown(rows: list[list[Any]]) -> str:
    cleaned = [["" if cell is None else str(cell).replace("\n", " ").strip() for cell in r] for r in rows if r]
    if not cleaned:
        return ""
    ncols = max(len(r) for r in cleaned)
    norm = [r + [""] * (ncols - len(r)) for r in cleaned]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * ncols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def parse_p2_docling(
    pages: list[DocumentPage],
    pdf_paths: dict[str, str] | None = None,
    cache_dir: str | Path | None = None,
) -> ParseOutput:
    """P2: Structured Markdown + table extraction via Docling (with PyMuPDF/pdfplumber fallback)."""
    cache_file = Path(cache_dir) / "p2_docling_cache.json" if cache_dir else None
    if cache_file and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        page_texts = {(p.doc_id, p.page_idx): cached["texts"].get(p.uid, "") for p in pages}
        chunks = [ParsedChunk(p.doc_id, p.page_idx, 0, page_texts[p.page_key], "P2_docling") for p in pages]
        return ParseOutput("P2_docling", chunks, page_texts, float(cached.get("ingest_seconds", 0.0)))

    t0 = time.perf_counter()
    page_texts: dict[tuple[str, int], str] = {}
    used_backend = "pymupdf_tables"

    # Attempt Docling on GPU/full installs first
    docling_ok = False
    if pdf_paths:
        try:
            from docling.document_converter import DocumentConverter

            converter = DocumentConverter()
            doc_md_by_page: dict[tuple[str, int], list[str]] = {}
            for doc_id, pdf_path in pdf_paths.items():
                result = converter.convert(pdf_path)
                doc = result.document
                # Export per-page markdown if supported, else full markdown
                page_count = len(getattr(doc, "pages", {}) or {})
                if page_count > 0:
                    for p_no in sorted(doc.pages.keys()):
                        try:
                            md = doc.export_to_markdown(page_no=p_no)
                        except TypeError:
                            md = doc.export_to_markdown()
                        doc_md_by_page.setdefault((doc_id, p_no - 1), []).append(md)
                else:
                    doc_md_by_page.setdefault((doc_id, 0), []).append(doc.export_to_markdown())
            for p in pages:
                if p.page_key in doc_md_by_page:
                    page_texts[p.page_key] = "\n\n".join(doc_md_by_page[p.page_key]).strip()
                else:
                    page_texts[p.page_key] = (p.layout_text or p.native_text or "").strip()
            docling_ok = True
            used_backend = "docling"
        except Exception:
            docling_ok = False

    if not docling_ok:
        # Structured fallback using PyMuPDF table detection (works on CPU with zero extra deps)
        try:
            import fitz

            opened: dict[str, Any] = {}
            for p in pages:
                src = (pdf_paths or {}).get(p.doc_id) or p.metadata.get("source_pdf")
                if src and Path(src).exists():
                    if src not in opened:
                        opened[src] = fitz.open(src)
                    fdoc = opened[src]
                    if 0 <= p.page_idx < len(fdoc):
                        fpage = fdoc[p.page_idx]
                        parts: list[str] = [(p.layout_text or p.native_text or "").strip()]
                        try:
                            tabs = fpage.find_tables()
                            for t in getattr(tabs, "tables", []):
                                md = _table_rows_to_markdown(t.extract())
                                if md:
                                    parts.append(md)
                        except Exception:
                            pass
                        page_texts[p.page_key] = "\n\n".join(x for x in parts if x).strip()
                        continue
                page_texts[p.page_key] = (p.layout_text or p.native_text or "").strip()
            for fdoc in opened.values():
                fdoc.close()
        except Exception:
            for p in pages:
                page_texts[p.page_key] = (p.layout_text or p.native_text or "").strip()

    elapsed = time.perf_counter() - t0
    chunks = [ParsedChunk(p.doc_id, p.page_idx, 0, page_texts[p.page_key], f"P2_{used_backend}") for p in pages]

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "backend": used_backend,
                    "ingest_seconds": elapsed,
                    "texts": {p.uid: page_texts[p.page_key] for p in pages},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return ParseOutput("P2_docling", chunks, page_texts, elapsed)


VLM_INGEST_PROMPT = (
    "Transcribe this document page faithfully into clean GitHub-Flavored Markdown. "
    "Preserve exact numbers, identifiers (distinguish 0 vs O and 1 vs l vs I), footnotes, "
    "and convert every table into a Markdown pipe table. "
    "For every chart or figure, extract a structured list of all visible labels, series names, and exact numeric values. "
    "Do not summarize or omit details."
)


def parse_p3_vlm_ingest(
    pages: list[DocumentPage],
    generator: Any,
    cache_dir: str | Path | None = None,
) -> ParseOutput:
    """P3: Run VLM once per page at ingestion time to produce structured Markdown."""
    cache_file = Path(cache_dir) / "p3_vlm_ingest_cache.json" if cache_dir else None
    if cache_file and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        page_texts = {(p.doc_id, p.page_idx): cached["texts"].get(p.uid, "") for p in pages}
        chunks = [ParsedChunk(p.doc_id, p.page_idx, 0, page_texts[p.page_key], "P3_vlm_ingest") for p in pages]
        return ParseOutput(
            "P3_vlm_ingest",
            chunks,
            page_texts,
            float(cached.get("ingest_seconds", 0.0)),
            int(cached.get("generated_tokens", 0)),
        )

    t0 = time.perf_counter()
    page_texts: dict[tuple[str, int], str] = {}
    total_gen_tokens = 0

    for p in pages:
        res = generator.generate(
            question=VLM_INGEST_PROMPT,
            texts=[],
            image_paths=[p.image_path],
            mode="images",
            max_new_tokens=768,
        )
        txt = res.answer.strip()
        page_texts[p.page_key] = txt if txt else (p.layout_text or p.native_text or "")
        total_gen_tokens += int(res.output_tokens)

    elapsed = time.perf_counter() - t0
    chunks = [ParsedChunk(p.doc_id, p.page_idx, 0, page_texts[p.page_key], "P3_vlm_ingest") for p in pages]

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "ingest_seconds": elapsed,
                    "generated_tokens": total_gen_tokens,
                    "texts": {p.uid: page_texts[p.page_key] for p in pages},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return ParseOutput("P3_vlm_ingest", chunks, page_texts, elapsed, generated_tokens=total_gen_tokens)
