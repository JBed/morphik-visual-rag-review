"""Exact MaxSim, Binary Quantization (Hamming), and MUVERA Fixed-Dimensional Encodings.

Implements the core compression algorithm from:
  Dhulipala et al. (2024), "MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings"
  (arXiv:2405.19504)
so recall loss, index memory (MB / 1k pages), and latency can be measured directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

# Precomputed popcount lookup table for uint8 values (0..255)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize numpy array safely."""
    arr = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(denom, eps)


def exact_maxsim_score(q_emb: np.ndarray, d_emb: np.ndarray) -> float:
    """Compute ColBERT/ColPali late-interaction MaxSim (Chamfer) score."""
    q = l2_normalize(q_emb)
    d = l2_normalize(d_emb)
    sim = q @ d.T  # (Nq, Nd)
    return float(np.sum(np.max(sim, axis=1)))


def exact_maxsim_search(
    q_emb: np.ndarray,
    doc_embs: list[np.ndarray],
    top_k: int = 5,
) -> tuple[list[tuple[int, float]], float]:
    """Brute-force exact MaxSim scoring over all document multi-vectors."""
    t0 = time.perf_counter()
    q = l2_normalize(q_emb)
    scores = np.empty(len(doc_embs), dtype=np.float32)
    for i, d_emb in enumerate(doc_embs):
        sim = q @ d_emb.T
        scores[i] = float(np.sum(np.max(sim, axis=1)))
    order = np.argsort(-scores)[:top_k]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return [(int(i), float(scores[i])) for i in order], latency_ms


def pack_binary(x: np.ndarray) -> np.ndarray:
    """Pack sign bits (x >= 0) of shape (..., D) into uint8 bytes of shape (..., ceil(D/8))."""
    bits = (x >= 0).astype(np.uint8)
    return np.packbits(bits, axis=-1)


class BinaryQuantizedIndex:
    """1-bit binary-quantized MaxSim index using XOR + popcount Hamming similarity."""

    def __init__(self, doc_embs: list[np.ndarray]) -> None:
        self.dim = int(doc_embs[0].shape[-1]) if doc_embs else 0
        self.packed_docs = [pack_binary(l2_normalize(d)) for d in doc_embs]
        self.total_bytes = sum(arr.nbytes for arr in self.packed_docs)

    @property
    def mb_per_1k_pages(self) -> float:
        n = max(len(self.packed_docs), 1)
        return (self.total_bytes / n) * 1000.0 / (1024.0 * 1024.0)

    def search(
        self,
        q_emb: np.ndarray,
        top_k: int = 5,
    ) -> tuple[list[tuple[int, float]], float]:
        t0 = time.perf_counter()
        q_bin = pack_binary(l2_normalize(q_emb))  # (Nq, B)
        scores = np.empty(len(self.packed_docs), dtype=np.float32)
        for i, d_bin in enumerate(self.packed_docs):
            # Broadcast XOR: (Nq, Nd, B) -> popcount -> Hamming similarity
            xor = np.bitwise_xor(q_bin[:, None, :], d_bin[None, :, :])
            hamming_dist = _POPCOUNT_LUT[xor].sum(axis=-1)  # (Nq, Nd)
            hamming_sim = self.dim - 2.0 * hamming_dist
            scores[i] = float(np.sum(np.max(hamming_sim, axis=1)))
        order = np.argsort(-scores)[:top_k]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return [(int(i), float(scores[i])) for i in order], latency_ms


class MuveraFDEEncoder:
    """Fixed-Dimensional Encoding (FDE) encoder via SimHash space partitioning."""

    def __init__(
        self,
        dim: int,
        num_repetitions: int = 8,
        simhash_dim: int = 4,
        proj_dim: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.num_repetitions = num_repetitions
        self.simhash_dim = simhash_dim
        self.num_buckets = 1 << simhash_dim
        self.proj_dim = proj_dim if proj_dim is not None else dim
        self.rng = np.random.default_rng(seed)

        # R sets of k_sim Gaussian hyperplanes: (R, k_sim, dim)
        self.hyperplanes = self.rng.standard_normal(
            (num_repetitions, simhash_dim, dim)
        ).astype(np.float32)
        self._bit_weights = (1 << np.arange(simhash_dim, dtype=np.int32))

        if proj_dim is not None and proj_dim != dim:
            scale = 1.0 / np.sqrt(proj_dim)
            self.proj_mats: np.ndarray | None = (
                self.rng.choice([-1.0, 1.0], size=(num_repetitions, dim, proj_dim)).astype(np.float32)
                * scale
            )
        else:
            self.proj_mats = None

    @property
    def output_dim(self) -> int:
        return self.num_repetitions * self.num_buckets * self.proj_dim

    def _bucket_ids(self, x: np.ndarray, rep: int) -> np.ndarray:
        """Assign each vector in x (N, D) to a bucket ID in [0, 2^k_sim)."""
        signs = (x @ self.hyperplanes[rep].T) >= 0  # (N, k_sim)
        return (signs.astype(np.int32) * self._bit_weights).sum(axis=-1)

    def _project(self, x: np.ndarray, rep: int) -> np.ndarray:
        if self.proj_mats is None:
            return x
        return x @ self.proj_mats[rep]

    def encode_doc(self, doc_emb: np.ndarray) -> np.ndarray:
        """Encode a document multi-vector (Nd, D) into a single FDE vector."""
        d = l2_normalize(doc_emb)
        fde = np.zeros((self.num_repetitions, self.num_buckets, self.proj_dim), dtype=np.float32)
        all_buckets = np.arange(self.num_buckets, dtype=np.int32)

        for r in range(self.num_repetitions):
            buckets = self._bucket_ids(d, r)
            proj_d = self._project(d, r)
            counts = np.zeros(self.num_buckets, dtype=np.float32)
            for b in range(self.num_buckets):
                mask = buckets == b
                if np.any(mask):
                    fde[r, b] = proj_d[mask].mean(axis=0)
                    counts[b] = float(np.sum(mask))

            # MUVERA empty-cluster fill: assign empty buckets to nearest occupied bucket by Hamming distance
            empty = np.where(counts == 0)[0]
            if len(empty) > 0 and len(buckets) > 0:
                xor = np.bitwise_xor(empty[:, None], buckets[None, :])
                # Vectorized Hamming distance for bucket IDs
                ham_dist = _POPCOUNT_LUT[xor.astype(np.uint8)] if xor.max() < 256 else xor
                nearest_idx = np.argmin(ham_dist, axis=1)
                for e_pos, b in enumerate(empty):
                    fde[r, b] = proj_d[nearest_idx[e_pos]]

        flat = fde.reshape(-1)
        return flat / max(np.sqrt(self.num_repetitions), 1.0)

    def encode_query(self, q_emb: np.ndarray) -> np.ndarray:
        """Encode a query multi-vector (Nq, D) into a single FDE vector (sums per bucket)."""
        q = l2_normalize(q_emb)
        fde = np.zeros((self.num_repetitions, self.num_buckets, self.proj_dim), dtype=np.float32)
        for r in range(self.num_repetitions):
            buckets = self._bucket_ids(q, r)
            proj_q = self._project(q, r)
            for b in range(self.num_buckets):
                mask = buckets == b
                if np.any(mask):
                    fde[r, b] = proj_q[mask].sum(axis=0)
        flat = fde.reshape(-1)
        return flat / max(np.sqrt(self.num_repetitions), 1.0)


@dataclass
class IndexStats:
    """Memory and timing statistics for a retrieval index backend."""

    backend_name: str
    index_bytes: int
    mb_per_1k_pages: float
    build_ms: float
    config: dict[str, Any]


class MuveraIndex:
    """Single-vector MUVERA FDE index with optional exact MaxSim top-M reranking."""

    def __init__(
        self,
        doc_embs: list[np.ndarray],
        num_repetitions: int = 8,
        simhash_dim: int = 4,
        proj_dim: int | None = None,
        seed: int = 42,
        keep_raw_for_rerank: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.dim = int(doc_embs[0].shape[-1])
        self.encoder = MuveraFDEEncoder(
            dim=self.dim,
            num_repetitions=num_repetitions,
            simhash_dim=simhash_dim,
            proj_dim=proj_dim,
            seed=seed,
        )
        self.doc_fdes = np.vstack([self.encoder.encode_doc(d) for d in doc_embs]).astype(np.float32)
        self.doc_embs = [l2_normalize(d) for d in doc_embs] if keep_raw_for_rerank else None
        self.build_ms = (time.perf_counter() - t0) * 1000.0

        self.fde_bytes = int(self.doc_fdes.nbytes)
        self.raw_bytes = int(sum(d.nbytes for d in doc_embs))

    @property
    def fde_mb_per_1k_pages(self) -> float:
        n = max(self.doc_fdes.shape[0], 1)
        return (self.fde_bytes / n) * 1000.0 / (1024.0 * 1024.0)

    def search(
        self,
        q_emb: np.ndarray,
        top_k: int = 5,
        rerank_top_m: int = 0,
    ) -> tuple[list[tuple[int, float]], float]:
        t0 = time.perf_counter()
        q_fde = self.encoder.encode_query(q_emb)
        approx_scores = self.doc_fdes @ q_fde

        if rerank_top_m > 0 and self.doc_embs is not None:
            m = min(max(rerank_top_m, top_k), len(self.doc_embs))
            cand_idx = np.argpartition(-approx_scores, m - 1)[:m] if m < len(approx_scores) else np.arange(len(approx_scores))
            q_norm = l2_normalize(q_emb)
            reranked: list[tuple[int, float]] = []
            for ci in cand_idx:
                sim = q_norm @ self.doc_embs[int(ci)].T
                reranked.append((int(ci), float(np.sum(np.max(sim, axis=1)))))
            reranked.sort(key=lambda x: x[1], reverse=True)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return reranked[:top_k], latency_ms

        order = np.argsort(-approx_scores)[:top_k]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return [(int(i), float(approx_scores[i])) for i in order], latency_ms
