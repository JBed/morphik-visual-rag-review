"""Unified retrievers: BM25 (identifier-preserving), BGE-M3 dense, RRF hybrid, and ColPali/ColQwen2.5."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from visual_rag_bench.datasets.schema import DocumentPage
from visual_rag_bench.muvera import (
    BinaryQuantizedIndex,
    MuveraIndex,
    exact_maxsim_search,
    l2_normalize,
)


@dataclass
class RetrievedItem:
    """Single retrieved page/chunk."""

    doc_id: str
    page_idx: int
    score: float
    text: str = ""
    image_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_key(self) -> tuple[str, int]:
        return (self.doc_id, self.page_idx)


@dataclass
class RetrievalOutput:
    """Ranked retrieval results plus measured latency."""

    items: list[RetrievedItem]
    latency_ms: float
    extra: dict[str, Any] = field(default_factory=dict)


def identifier_preserving_tokenize(text: str) -> list[str]:
    """Tokenize text while preserving case-sensitive IDs/SKUs (e.g., SKU-0O1lI-842)."""
    if not text:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*", text)
    out: list[str] = []
    for tok in raw_tokens:
        # Emit exact case-sensitive token (weighted naturally if matched)
        out.append(tok)
        low = tok.lower()
        if low != tok and not any(c in tok for c in ("0", "O", "1", "l", "I")):
            out.append(low)
    return out


class BM25Retriever:
    """Lexical BM25 retriever preserving exact alphanumeric identifiers."""

    def __init__(self, pages: list[DocumentPage], page_texts: dict[tuple[str, int], str]) -> None:
        from rank_bm25 import BM25Okapi

        self.pages = pages
        self.page_texts = page_texts
        self.tokenized = [identifier_preserving_tokenize(page_texts.get(p.page_key, "")) for p in pages]
        # Avoid empty-corpus division errors
        safe_toks = [t if t else ["__empty__"] for t in self.tokenized]
        self.bm25 = BM25Okapi(safe_toks)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalOutput:
        t0 = time.perf_counter()
        q_toks = identifier_preserving_tokenize(query)
        scores = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)

        # Exact case-sensitive boost for confusable IDs/SKUs present in query
        query_ids = [t for t in q_toks if ("-" in t or "_" in t) and any(c.isdigit() for c in t)]
        if query_ids:
            for i, p in enumerate(self.pages):
                ptxt = self.page_texts.get(p.page_key, "")
                for qid in query_ids:
                    if qid in ptxt:
                        scores[i] += 10.0

        order = np.argsort(-scores)[:top_k]
        items = [
            RetrievedItem(
                doc_id=self.pages[i].doc_id,
                page_idx=self.pages[i].page_idx,
                score=float(scores[i]),
                text=self.page_texts.get(self.pages[i].page_key, ""),
                image_path=self.pages[i].image_path,
            )
            for i in order
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalOutput(items=items, latency_ms=latency_ms)


def _hash_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Fast deterministic bag-of-ngrams hashed embedding fallback for offline CPU tests."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        toks = identifier_preserving_tokenize(text)
        for tok in toks:
            h = hash(tok)
            mat[row_idx, h % dim] += 1.0 if (h & 1) == 0 else -1.0
    return l2_normalize(mat, axis=1)


class DenseTextRetriever:
    """Dense text retriever using BAAI/bge-m3 (or deterministic hash fallback on CPU dry runs)."""

    def __init__(
        self,
        pages: list[DocumentPage],
        page_texts: dict[tuple[str, int], str],
        model_id: str = "BAAI/bge-m3",
        batch_size: int = 32,
        use_mock: bool = False,
        shared_model: Any = None,
    ) -> None:
        self.pages = pages
        self.page_texts = page_texts
        self.model_id = model_id
        self.use_mock = use_mock
        self.batch_size = batch_size
        self.model: Any = None
        self._query_cache: dict[str, np.ndarray] = {}
        texts = [page_texts.get(p.page_key, "") for p in pages]

        t0 = time.perf_counter()
        if use_mock:
            self.doc_embs = _hash_embed(texts, dim=384)
        else:
            if shared_model is not None:
                self.model = shared_model
            else:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_id)
            embs = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            self.doc_embs = np.asarray(embs, dtype=np.float32)
        self.ingest_seconds = time.perf_counter() - t0
        self.index_bytes = int(self.doc_embs.nbytes)

    def precompute_query_embeddings(self, queries: list[str], batch_size: int | None = None) -> None:
        """Cache query embeddings on CPU so retrieval works with 0 GB VRAM after unload()."""
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_cache]
        if not missing:
            return
        if self.use_mock:
            embs = _hash_embed(missing, dim=self.doc_embs.shape[1])
        else:
            if self.model is None:
                raise RuntimeError("DenseTextRetriever model is unloaded; call precompute_query_embeddings first.")
            bs = batch_size or self.batch_size
            embs = np.asarray(
                self.model.encode(
                    missing,
                    batch_size=bs,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )
        for q, emb in zip(missing, embs):
            self._query_cache[q] = emb

    def unload(self) -> None:
        """Release model reference while retaining doc_embs and cached query vectors on CPU."""
        self.model = None

    @property
    def mb_per_1k_pages(self) -> float:
        n = max(len(self.pages), 1)
        return (self.index_bytes / n) * 1000.0 / (1024.0 * 1024.0)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalOutput:
        t0 = time.perf_counter()
        if query in self._query_cache:
            q_emb = self._query_cache[query]
        elif self.use_mock:
            q_emb = _hash_embed([query], dim=self.doc_embs.shape[1])[0]
        else:
            if self.model is None:
                raise RuntimeError(f"DenseTextRetriever unloaded without cached embedding for query: {query[:60]}")
            q_emb = np.asarray(
                self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0],
                dtype=np.float32,
            )
            self._query_cache[query] = q_emb
        scores = self.doc_embs @ q_emb
        order = np.argsort(-scores)[:top_k]
        items = [
            RetrievedItem(
                doc_id=self.pages[i].doc_id,
                page_idx=self.pages[i].page_idx,
                score=float(scores[i]),
                text=self.page_texts.get(self.pages[i].page_key, ""),
                image_path=self.pages[i].image_path,
            )
            for i in order
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalOutput(items=items, latency_ms=latency_ms)


class HybridRRFRetriever:
    """Weighted Reciprocal Rank Fusion over any list of retrievers."""

    def __init__(
        self,
        retrievers: list[Any],
        weights: list[float] | None = None,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> None:
        self.retrievers = retrievers
        self.weights = weights if weights is not None else [1.0] * len(retrievers)
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalOutput:
        t0 = time.perf_counter()
        cand_k = max(self.candidate_k, top_k)
        rrf_scores: dict[tuple[str, int], float] = {}
        item_map: dict[tuple[str, int], RetrievedItem] = {}

        for ret, w in zip(self.retrievers, self.weights):
            out = ret.retrieve(query, top_k=cand_k)
            for rank, item in enumerate(out.items):
                key = item.page_key
                rrf_scores[key] = rrf_scores.get(key, 0.0) + w / (self.rrf_k + rank + 1)
                if key not in item_map or (not item_map[key].text and item.text):
                    item_map[key] = item

        ranked_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        items = [
            RetrievedItem(
                doc_id=item_map[k].doc_id,
                page_idx=item_map[k].page_idx,
                score=float(rrf_scores[k]),
                text=item_map[k].text,
                image_path=item_map[k].image_path,
                metadata=dict(item_map[k].metadata),
            )
            for k in ranked_keys
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalOutput(items=items, latency_ms=latency_ms)


def expand_with_padding(
    items: list[RetrievedItem],
    page_map: dict[tuple[str, int], DocumentPage],
    page_texts: dict[tuple[str, int], str] | None = None,
    padding: int = 1,
) -> list[RetrievedItem]:
    """Replicate Morphik's padding=1 adjacent-page context expansion cleanly."""
    if padding <= 0:
        return items
    seen: set[tuple[str, int]] = set()
    expanded: list[RetrievedItem] = []
    for item in items:
        for delta in range(-padding, padding + 1):
            key = (item.doc_id, item.page_idx + delta)
            if key in seen or key not in page_map:
                continue
            seen.add(key)
            p = page_map[key]
            txt = page_texts.get(key, p.layout_text) if page_texts else (item.text if delta == 0 else p.layout_text)
            expanded.append(
                RetrievedItem(
                    doc_id=p.doc_id,
                    page_idx=p.page_idx,
                    score=item.score if delta == 0 else item.score * 0.99,
                    text=txt,
                    image_path=p.image_path,
                    metadata={"padded_from": item.page_idx, "delta": delta},
                )
            )
    return expanded


class VisualMultiVectorRetriever:
    """ColPali / ColQwen2.5 multi-vector visual retriever with Exact / BQ / MUVERA backends."""

    def __init__(
        self,
        pages: list[DocumentPage],
        model_id: str = "vidore/colqwen2.5-v0.2",
        batch_size: int = 8,
        cache_dir: str | Path | None = None,
        page_texts: dict[tuple[str, int], str] | None = None,
        backend: str = "exact_maxsim",
        muvera_repetitions: int = 8,
        muvera_simhash_dim: int = 4,
        rerank_top_m: int = 20,
    ) -> None:
        self.pages = pages
        self.model_id = model_id
        self.batch_size = batch_size
        self.page_texts = page_texts or {p.page_key: p.layout_text for p in pages}
        self.backend = backend
        self.rerank_top_m = rerank_top_m
        self.model: Any = None
        self.processor: Any = None
        self.device: str = "cpu"
        self._query_cache: dict[str, np.ndarray] = {}

        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.doc_embs: list[np.ndarray] = []
        self.ingest_seconds = 0.0
        self._load_or_embed_pages()

        self.raw_bytes = sum(arr.nbytes for arr in self.doc_embs)
        self.bq_index: BinaryQuantizedIndex | None = None
        self.muvera_index: MuveraIndex | None = None
        if backend == "binary_maxsim":
            self.bq_index = BinaryQuantizedIndex(self.doc_embs)
        elif backend == "muvera_fde":
            self.muvera_index = MuveraIndex(
                self.doc_embs,
                num_repetitions=muvera_repetitions,
                simhash_dim=muvera_simhash_dim,
            )

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        if "colqwen2.5" in self.model_id.lower() or "colqwen2_5" in self.model_id.lower():
            from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

            self.model = ColQwen2_5.from_pretrained(self.model_id, torch_dtype=dtype, device_map=self.device).eval()
            self.processor = ColQwen2_5_Processor.from_pretrained(self.model_id)
        elif "colqwen" in self.model_id.lower():
            from colpali_engine.models import ColQwen2, ColQwen2Processor

            self.model = ColQwen2.from_pretrained(self.model_id, torch_dtype=dtype, device_map=self.device).eval()
            self.processor = ColQwen2Processor.from_pretrained(self.model_id)
        else:
            from colpali_engine.models import ColPali, ColPaliProcessor

            self.model = ColPali.from_pretrained(self.model_id, torch_dtype=dtype, device_map=self.device).eval()
            self.processor = ColPaliProcessor.from_pretrained(self.model_id)

    def _cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        slug = self.model_id.replace("/", "__")
        return self.cache_dir / f"{slug}_doc_embs.npz"

    def _load_or_embed_pages(self) -> None:
        cpath = self._cache_path()
        if cpath and cpath.exists():
            data = np.load(str(cpath))
            if all(p.uid in data.files for p in self.pages):
                self.doc_embs = [l2_normalize(data[p.uid].astype(np.float32)) for p in self.pages]
                return

        import torch
        from PIL import Image

        self._ensure_model()
        t0 = time.perf_counter()
        embs: list[np.ndarray] = []
        for start in range(0, len(self.pages), self.batch_size):
            batch_pages = self.pages[start : start + self.batch_size]
            images = [Image.open(p.image_path).convert("RGB") for p in batch_pages]
            inputs = self.processor.process_images(images).to(self.device)
            with torch.no_grad():
                out = self.model(**inputs)
            for row in out:
                embs.append(l2_normalize(row.float().cpu().numpy()))
            for im in images:
                im.close()
        self.ingest_seconds = time.perf_counter() - t0
        self.doc_embs = embs

        if cpath:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(cpath),
                **{p.uid: emb.astype(np.float16) for p, emb in zip(self.pages, self.doc_embs)},
            )

    def encode_query(self, query: str) -> np.ndarray:
        if query in self._query_cache:
            return self._query_cache[query]
        import torch

        self._ensure_model()
        inputs = self.processor.process_queries([query]).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        emb = l2_normalize(out[0].float().cpu().numpy())
        self._query_cache[query] = emb
        return emb

    def precompute_query_embeddings(self, queries: list[str]) -> None:
        """Cache all query multi-vectors on CPU so retrieval works with 0 GB VRAM after unload()."""
        for q in dict.fromkeys(queries):
            if q not in self._query_cache:
                self.encode_query(q)

    def unload(self) -> None:
        """Free visual model weights & processor while keeping cached CPU embeddings."""
        from visual_rag_bench.config import release_gpu_memory

        self.model = None
        self.processor = None
        release_gpu_memory()

    @property
    def mb_per_1k_pages(self) -> float:
        n = max(len(self.doc_embs), 1)
        if self.backend == "binary_maxsim" and self.bq_index is not None:
            return self.bq_index.mb_per_1k_pages
        if self.backend == "muvera_fde" and self.muvera_index is not None:
            return self.muvera_index.fde_mb_per_1k_pages
        return (self.raw_bytes / n) * 1000.0 / (1024.0 * 1024.0)

    def retrieve_from_emb(self, q_emb: np.ndarray, top_k: int = 5) -> RetrievalOutput:
        if self.backend == "binary_maxsim" and self.bq_index is not None:
            ranked, latency_ms = self.bq_index.search(q_emb, top_k=top_k)
        elif self.backend == "muvera_fde" and self.muvera_index is not None:
            ranked, latency_ms = self.muvera_index.search(
                q_emb, top_k=top_k, rerank_top_m=self.rerank_top_m
            )
        else:
            ranked, latency_ms = exact_maxsim_search(q_emb, self.doc_embs, top_k=top_k)

        items = [
            RetrievedItem(
                doc_id=self.pages[i].doc_id,
                page_idx=self.pages[i].page_idx,
                score=score,
                text=self.page_texts.get(self.pages[i].page_key, ""),
                image_path=self.pages[i].image_path,
            )
            for i, score in ranked
        ]
        return RetrievalOutput(items=items, latency_ms=latency_ms)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalOutput:
        q_emb = self.encode_query(query)
        return self.retrieve_from_emb(q_emb, top_k=top_k)
