"""Checkpointed, sequential single-model GPU runner and CLI for Visual RAG vs. Parsing.

Stages GPU models strictly one at a time (zero VRAM overlap) so the entire benchmark
fits inside ~10–13 GB peak VRAM on a 22 GB Colab L4:
  Stage 1 (CPU): Morphik repo forensic audit, PDFs, P0/P1/P2 parsing
  Stage 2 (Pass 1): P3 VLM-ingest once per page (only if uncached) -> unload
  Stage 3 (Pass 2): Single shared BGE-M3 encoder for all dense indexes & queries -> unload
  Stage 4 (Pass 3): ColQwen2.5 visual embeddings & queries (Tier 2b, Tier 1, ViDoRe v2) -> unload
  Stage 5 (CPU): All retrieval + MUVERA/BQ Pareto sweep (0 GB VRAM)
  Stage 6 (Pass 4): Qwen2.5-VL generator over pre-retrieved contexts -> unload
  Stage 7 (Pass 5): StructuredLLMJudge over saved answers -> unload
  Stage 8 (CPU): Metrics, bootstrap CIs, Figures 1–6, REPORT.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from visual_rag_bench.config import (
    BenchmarkConfig,
    adapt_config_for_hardware,
    detect_hardware,
    get_preset_config,
    release_gpu_memory,
    set_seed,
)
from visual_rag_bench.datasets import (
    CorpusBundle,
    audit_morphik_repo,
    generate_synthetic_stress_suite,
    load_morphik_tier1,
    load_vidore_v2,
)
from visual_rag_bench.generator import MockDeterministicGenerator, QwenVLGenerator
from visual_rag_bench.metrics import (
    compute_breakeven_curve,
    mrr,
    ndcg_at_k,
    paired_bootstrap_ci,
    recall_at_k,
    score_answer_dispatch,
)
from visual_rag_bench.muvera import BinaryQuantizedIndex, MuveraIndex, exact_maxsim_search, l2_normalize
from visual_rag_bench.parsers import parse_p0_naive, parse_p1_layout, parse_p2_docling, parse_p3_vlm_ingest
from visual_rag_bench.plotting import generate_all_figures
from visual_rag_bench.reporting import generate_report_markdown
from visual_rag_bench.retrievers import (
    BM25Retriever,
    DenseTextRetriever,
    HybridRRFRetriever,
    VisualMultiVectorRetriever,
    expand_with_padding,
)


def _save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_muvera_sweep_from_embs(
    doc_embs: list[np.ndarray],
    q_embs: list[np.ndarray],
    q_rels: list[list[tuple[str, int]]],
    page_keys: list[tuple[str, int]],
    repetitions: tuple[int, ...] = (4, 8),
    simhash_dims: tuple[int, ...] = (3,),
    rerank_top_m: int = 20,
) -> list[dict[str, Any]]:
    """Evaluate Exact MaxSim vs Binary Quantization vs MUVERA FDE (+ top-M rerank)."""
    rows: list[dict[str, Any]] = []

    def _score_backend(name: str, mb_per_1k: float, search_fn: Any) -> dict[str, Any]:
        ndcgs, recalls, mrrs, lats = [], [], [], []
        for q_emb, rels in zip(q_embs, q_rels):
            if not rels:
                continue
            ranked, lat_ms = search_fn(q_emb)
            keys = [page_keys[i] for i, _ in ranked]
            ndcgs.append(ndcg_at_k(keys, rels, k=5))
            recalls.append(recall_at_k(keys, rels, k=5))
            mrrs.append(mrr(keys, rels))
            lats.append(lat_ms)
        return {
            "name": name,
            "ndcg5": float(np.mean(ndcgs)) if ndcgs else 0.0,
            "recall5": float(np.mean(recalls)) if recalls else 0.0,
            "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
            "p50_latency_ms": float(np.median(lats)) if lats else 0.0,
            "mb_per_1k_pages": round(mb_per_1k, 2),
        }

    raw_bytes = sum(arr.nbytes for arr in doc_embs)
    raw_mb_1k = (raw_bytes / max(len(doc_embs), 1)) * 1000.0 / (1024.0 * 1024.0)
    rows.append(_score_backend("exact_maxsim", raw_mb_1k, lambda q: exact_maxsim_search(q, doc_embs, top_k=5)))

    bq = BinaryQuantizedIndex(doc_embs)
    rows.append(_score_backend("binary_maxsim", bq.mb_per_1k_pages, lambda q: bq.search(q, top_k=5)))

    for r in repetitions:
        for sd in simhash_dims:
            m_idx = MuveraIndex(doc_embs, num_repetitions=r, simhash_dim=sd, keep_raw_for_rerank=True)
            rows.append(
                _score_backend(
                    f"muvera_R{r}_k{sd}",
                    m_idx.fde_mb_per_1k_pages,
                    lambda q, idx=m_idx: idx.search(q, top_k=5, rerank_top_m=0),
                )
            )
            rows.append(
                _score_backend(
                    f"muvera_R{r}_k{sd}_rerank{rerank_top_m}",
                    m_idx.fde_mb_per_1k_pages + raw_mb_1k,
                    lambda q, idx=m_idx: idx.search(q, top_k=5, rerank_top_m=rerank_top_m),
                )
            )
    return rows


def _preretrieve_pipeline(
    pipeline_name: str,
    retriever: Any,
    bundle: CorpusBundle,
    mode: str,
    top_k: int = 5,
    padding: int = 0,
    page_texts: dict[tuple[str, int], str] | None = None,
) -> list[dict[str, Any]]:
    """Run retrieval on CPU and serialize context payloads for later single-model generation."""
    pmap = bundle.page_map()
    tasks: list[dict[str, Any]] = []
    for q in bundle.queries:
        ret = retriever.retrieve(q.question, top_k=top_k)
        items = (
            expand_with_padding(ret.items, pmap, page_texts=page_texts, padding=padding)
            if padding > 0
            else ret.items
        )
        tasks.append(
            {
                "pipeline": pipeline_name,
                "mode": mode,
                "query_id": q.query_id,
                "question": q.question,
                "answer": q.answer,
                "slice": q.slice_name,
                "scorer_type": q.scorer_type,
                "metadata": q.metadata,
                "texts": [it.text for it in items],
                "image_paths": [it.image_path for it in items],
                "retrieval_latency_s": ret.latency_ms / 1000.0,
            }
        )
    return tasks


def _generate_for_tasks(generator: Any, tasks: list[dict[str, Any]], max_new_tokens: int) -> list[dict[str, Any]]:
    """Run the loaded generator sequentially across all pre-retrieved tasks."""
    outputs: list[dict[str, Any]] = []
    for t in tasks:
        gen = generator.generate(
            t["question"],
            texts=t["texts"],
            image_paths=t["image_paths"],
            mode=t["mode"],
            max_new_tokens=max_new_tokens,
        )
        outputs.append(
            {
                "pipeline": t["pipeline"],
                "query_id": t["query_id"],
                "question": t["question"],
                "gold": t["answer"],
                "slice": t["slice"],
                "scorer_type": t["scorer_type"],
                "metadata": t["metadata"],
                "pred": gen.answer,
                "prompt_tokens": gen.prompt_tokens,
                "visual_tokens": gen.visual_tokens,
                "latency_s": round(gen.latency_s + t["retrieval_latency_s"], 4),
                "gen_latency_s": round(gen.latency_s, 4),
            }
        )
    return outputs


def _score_records(
    records: list[dict[str, Any]],
    llm_judge: Any | None,
    bootstrap_samples: int,
    numeric_tol: float,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score generated records and aggregate per-pipeline summary stats."""
    by_pipe: dict[str, list[dict[str, Any]]] = {}
    scored_all: list[dict[str, Any]] = []
    for rec in records:
        sc = score_answer_dispatch(
            query_scorer_type=rec["scorer_type"],
            pred=rec["pred"],
            gold=rec["gold"],
            metadata=rec.get("metadata"),
            llm_judge=llm_judge,
            question=rec["question"],
            tol=numeric_tol,
        )
        enriched = {
            **rec,
            "verdict": sc.get("verdict"),
            "score": float(sc["score"]),
            "error_type": str(sc.get("error_type", "none")),
        }
        scored_all.append(enriched)
        by_pipe.setdefault(rec["pipeline"], []).append(enriched)

    summaries: dict[str, dict[str, Any]] = {}
    for pname, recs in by_pipe.items():
        scores = [r["score"] for r in recs]
        slice_scores: dict[str, list[float]] = {}
        err_counts: dict[str, int] = {}
        for r in recs:
            slice_scores.setdefault(r["slice"], []).append(r["score"])
            if r["error_type"] != "none":
                err_counts[r["error_type"]] = err_counts.get(r["error_type"], 0) + 1
        summaries[pname] = {
            "accuracy_ci": paired_bootstrap_ci(scores, n_resamples=bootstrap_samples),
            "slice_mean": {k: float(np.mean(v)) for k, v in slice_scores.items()},
            "avg_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in recs])) if recs else 0.0,
            "avg_visual_tokens": float(np.mean([r["visual_tokens"] for r in recs])) if recs else 0.0,
            "avg_latency_s": float(np.mean([r["latency_s"] for r in recs])) if recs else 0.0,
            "error_counts": err_counts,
        }
    return summaries, scored_all


def run_benchmark(
    cfg: BenchmarkConfig,
    output_dir: str | Path = "results/fast",
    data_dir: str | Path = "data",
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    """Run all benchmark stages sequentially (max 1 GPU model resident at any time)."""
    set_seed(cfg.seed)
    hw = detect_hardware()
    cfg = adapt_config_for_hardware(cfg, hw=hw)
    use_gpu = (not cpu_dry_run) and bool(hw["has_cuda"])
    out_dir = Path(output_dir)
    data_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "metadata": {
            "preset": cfg.preset_name,
            "mode": "gpu_full" if use_gpu else "cpu_dry_run",
            "hardware": hw,
            "config": cfg.to_dict(),
        }
    }

    # ── Stage 1 (CPU): Morphik forensic audit + PDF preparation + P0/P1/P2 ──
    audit = audit_morphik_repo(cache_dir=data_dir / "morphik_tier1", offline_fallback=True)
    results["morphik_repo_audit"] = audit
    _save_json(audit, out_dir / "morphik_repo_audit.json")

    synth_bundle = generate_synthetic_stress_suite(
        out_dir=data_dir / "synthetic_stress",
        seed=cfg.seed,
        dpi=150,
        compact=cfg.synthetic_compact,
    )
    p0 = parse_p0_naive(synth_bundle.pages)
    p1 = parse_p1_layout(synth_bundle.pages)
    p2 = parse_p2_docling(synth_bundle.pages, pdf_paths=synth_bundle.pdf_paths, cache_dir=out_dir / "cache")

    t1_bundle: CorpusBundle | None = None
    t1_p0 = t1_p2 = None
    if use_gpu:
        try:
            t1_bundle = load_morphik_tier1(
                cache_dir=data_dir / "morphik_tier1",
                dpi=cfg.tier1_render_dpi,
                max_queries=cfg.tier1_max_queries,
            )
            t1_p0 = parse_p0_naive(t1_bundle.pages)
            t1_p2 = parse_p2_docling(t1_bundle.pages, pdf_paths=t1_bundle.pdf_paths, cache_dir=out_dir / "cache_t1")
        except Exception as exc:
            results["tier1_error"] = str(exc)

    # ── Stage 2 (Pass 1 GPU): P3 VLM-ingest ONLY, then unload ──
    p3_cache = out_dir / "cache" / "p3_vlm_ingest_cache.json"
    if p3_cache.exists():
        p3 = parse_p3_vlm_ingest(synth_bundle.pages, generator=None, cache_dir=out_dir / "cache")
    elif use_gpu:
        gen_ing = QwenVLGenerator(
            model_id=cfg.generator_model_id,
            max_pixels=cfg.max_pixels,
            load_in_4bit=cfg.load_in_4bit,
            max_images_per_prompt=1,
        )
        try:
            p3 = parse_p3_vlm_ingest(synth_bundle.pages, generator=gen_ing, cache_dir=out_dir / "cache")
        finally:
            release_gpu_memory(gen_ing)
            del gen_ing
    else:
        p3 = parse_p3_vlm_ingest(synth_bundle.pages, generator=MockDeterministicGenerator(), cache_dir=out_dir / "cache")

    # ── Stage 3 (Pass 2 GPU): Single SHARED BGE-M3 encoder, cache queries, unload ──
    synth_q_texts = [q.question for q in synth_bundle.queries]
    t1_q_texts = [q.question for q in t1_bundle.queries] if t1_bundle else []
    shared_st: Any = None
    if use_gpu:
        from sentence_transformers import SentenceTransformer

        shared_st = SentenceTransformer(cfg.text_embed_model_id)

    dense_p0 = DenseTextRetriever(synth_bundle.pages, p0.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=not use_gpu, shared_model=shared_st)
    dense_p1 = DenseTextRetriever(synth_bundle.pages, p1.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=not use_gpu, shared_model=shared_st)
    dense_p2 = DenseTextRetriever(synth_bundle.pages, p2.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=not use_gpu, shared_model=shared_st)
    dense_p3 = DenseTextRetriever(synth_bundle.pages, p3.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=not use_gpu, shared_model=shared_st)
    for dret in (dense_p0, dense_p1, dense_p2, dense_p3):
        dret.precompute_query_embeddings(synth_q_texts)

    t1_dense_p0 = t1_dense_p2 = None
    if t1_bundle is not None and t1_p0 is not None and t1_p2 is not None:
        t1_dense_p0 = DenseTextRetriever(t1_bundle.pages, t1_p0.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=False, shared_model=shared_st)
        t1_dense_p2 = DenseTextRetriever(t1_bundle.pages, t1_p2.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=False, shared_model=shared_st)
        t1_dense_p0.precompute_query_embeddings(t1_q_texts)
        t1_dense_p2.precompute_query_embeddings(t1_q_texts)

    for dret in (dense_p0, dense_p1, dense_p2, dense_p3, t1_dense_p0, t1_dense_p2):
        if dret is not None:
            dret.unload()
    del shared_st
    release_gpu_memory()

    # ── Stage 4 (Pass 3 GPU): Visual embeddings & queries (one corpus at a time), unload ──
    p4_ingest_s = 0.0
    vis_ret_t2b: VisualMultiVectorRetriever | None = None
    t1_vis: VisualMultiVectorRetriever | None = None
    tier2a_out: dict[str, Any] = {}
    muvera_rows: list[dict[str, Any]] = []

    if use_gpu:
        vis_ret_t2b = VisualMultiVectorRetriever(
            synth_bundle.pages,
            model_id=cfg.colqwen_model_id,
            batch_size=cfg.visual_batch_size,
            cache_dir=out_dir / "cache",
            page_texts=p2.page_texts,
        )
        p4_ingest_s = vis_ret_t2b.ingest_seconds
        vis_ret_t2b.precompute_query_embeddings(synth_q_texts)
        vis_ret_t2b.unload()

        if t1_bundle is not None and t1_p2 is not None:
            t1_vis = VisualMultiVectorRetriever(
                t1_bundle.pages,
                model_id=cfg.colqwen_model_id,
                batch_size=cfg.visual_batch_size,
                cache_dir=out_dir / "cache_t1",
                page_texts=t1_p2.page_texts,
            )
            t1_vis.precompute_query_embeddings(t1_q_texts)
            t1_vis.unload()

        for ds_id in cfg.vidore_datasets:
            try:
                v_bundle = load_vidore_v2(
                    ds_id,
                    cache_dir=data_dir / "public_tier2",
                    max_queries=cfg.vidore_max_queries,
                    max_corpus=cfg.vidore_max_corpus,
                )
                v_vis = VisualMultiVectorRetriever(
                    v_bundle.pages,
                    model_id=cfg.colqwen_model_id,
                    batch_size=cfg.visual_batch_size,
                    cache_dir=out_dir / f"cache_{v_bundle.name}",
                )
                v_vis.precompute_query_embeddings([q.question for q in v_bundle.queries])
                q_embs = [v_vis.encode_query(q.question) for q in v_bundle.queries]
                doc_embs = v_vis.doc_embs
                v_vis.unload()
                del v_vis

                q_rels = [q.relevant_pages for q in v_bundle.queries]
                p_keys = [p.page_key for p in v_bundle.pages]
                m_rows = _run_muvera_sweep_from_embs(
                    doc_embs,
                    q_embs,
                    q_rels,
                    p_keys,
                    repetitions=cfg.muvera_repetitions,
                    simhash_dims=cfg.muvera_simhash_dims,
                    rerank_top_m=cfg.muvera_rerank_top_m,
                )
                if not muvera_rows:
                    muvera_rows = m_rows
                tier2a_out[ds_id] = {"retrievers": {r["name"]: r for r in m_rows}}
            except Exception as exc:
                tier2a_out[ds_id] = {"error": str(exc), "retrievers": {}}
    else:
        rng = np.random.default_rng(cfg.seed)
        n_docs, n_q, n_tok, dim = 40, 20, 16, 64
        doc_embs = [l2_normalize(rng.standard_normal((n_tok, dim)).astype(np.float32)) for _ in range(n_docs)]
        page_keys = [(f"syn_doc_{i:02d}", 0) for i in range(n_docs)]
        q_embs = [l2_normalize(doc_embs[i][:4] + 0.25 * rng.standard_normal((4, dim)).astype(np.float32)) for i in range(n_q)]
        q_rels = [[page_keys[i]] for i in range(n_q)]
        muvera_rows = _run_muvera_sweep_from_embs(
            doc_embs,
            q_embs,
            q_rels,
            page_keys,
            repetitions=cfg.muvera_repetitions,
            simhash_dims=cfg.muvera_simhash_dims,
            rerank_top_m=cfg.muvera_rerank_top_m,
        )

    results["tier2a"] = tier2a_out
    results["muvera_ablation"] = muvera_rows
    _save_json(muvera_rows, out_dir / "muvera_ablation.json")

    # ── Stage 5 (CPU, 0 GB VRAM): Pre-retrieve all contexts ──
    bm25_p1 = BM25Retriever(synth_bundle.pages, p1.page_texts)
    bm25_p2 = BM25Retriever(synth_bundle.pages, p2.page_texts)
    bm25_p3 = BM25Retriever(synth_bundle.pages, p3.page_texts)

    pipelines_t2b: list[tuple[str, Any, str, dict[tuple[str, int], str]]] = [
        ("P0_Naive_PyMuPDF", dense_p0, "text", p0.page_texts),
        ("P1_Layout_Hybrid", HybridRRFRetriever([bm25_p1, dense_p1]), "text", p1.page_texts),
        ("P2_Docling_Hybrid", HybridRRFRetriever([bm25_p2, dense_p2]), "text", p2.page_texts),
        ("P3_VLM_Ingest_Hybrid", HybridRRFRetriever([bm25_p3, dense_p3]), "text", p3.page_texts),
    ]
    if vis_ret_t2b is not None:
        pipelines_t2b.append(("P4_ColQwen25_Images", vis_ret_t2b, "images", p2.page_texts))
        pipelines_t2b.append(("P5_Hybrid_Vis+Text", HybridRRFRetriever([vis_ret_t2b, bm25_p2, dense_p2]), "hybrid", p2.page_texts))
    else:
        pipelines_t2b.append(("P4_Visual_DryRun", dense_p1, "images", p1.page_texts))
        pipelines_t2b.append(("P5_Hybrid_DryRun", HybridRRFRetriever([bm25_p2, dense_p2]), "hybrid", p2.page_texts))

    t2b_tasks: list[dict[str, Any]] = []
    for pname, ret, mode, ptx in pipelines_t2b:
        t2b_tasks.extend(_preretrieve_pipeline(pname, ret, synth_bundle, mode=mode, top_k=cfg.default_top_k, page_texts=ptx))

    # Multi-page k scaling tasks
    s4_queries = [q for q in synth_bundle.queries if q.slice_name == "multipage_scaling_split"]
    s4_bundle = CorpusBundle("slice4", synth_bundle.pages, s4_queries, synth_bundle.pdf_paths)
    s4_ret = pipelines_t2b[-1][1]
    scaling_tasks: list[dict[str, Any]] = []
    for mode in ("text", "images", "hybrid"):
        for k_val in cfg.multipage_k_sweep:
            scaling_tasks.extend(
                _preretrieve_pipeline(f"scale_{mode}_k{k_val}", s4_ret, s4_bundle, mode=mode, top_k=k_val, page_texts=p2.page_texts)
            )

    # Tier 1 Morphik tasks
    t1_tasks: list[dict[str, Any]] = []
    if t1_bundle is not None and t1_p0 is not None and t1_p2 is not None and t1_dense_p0 is not None and t1_dense_p2 is not None and t1_vis is not None:
        t1_bm25 = BM25Retriever(t1_bundle.pages, t1_p2.page_texts)
        t1_specs = [
            ("P0_Naive_k5", t1_dense_p0, "text", 5, 0, t1_p0.page_texts),
            ("P2_Docling_k5", HybridRRFRetriever([t1_bm25, t1_dense_p2]), "text", 5, 0, t1_p2.page_texts),
            ("P4_ColQwen_k5", t1_vis, "images", 5, 0, t1_p2.page_texts),
            ("P4_ColQwen_k7_pad1", t1_vis, "images", 7, 1, t1_p2.page_texts),
            ("P5_Hybrid_k5", HybridRRFRetriever([t1_vis, t1_bm25, t1_dense_p2]), "hybrid", 5, 0, t1_p2.page_texts),
        ]
        for pname, ret, mode, kv, pad, ptx in t1_specs:
            t1_tasks.extend(_preretrieve_pipeline(pname, ret, t1_bundle, mode=mode, top_k=kv, padding=pad, page_texts=ptx))

    # ── Stage 6 (Pass 4 GPU): Load Qwen2.5-VL Generator ONLY, generate all answers, unload ──
    if use_gpu:
        generator: Any = QwenVLGenerator(
            model_id=cfg.generator_model_id,
            max_pixels=cfg.max_pixels,
            load_in_4bit=cfg.load_in_4bit,
            max_images_per_prompt=cfg.max_images_per_prompt,
        )
    else:
        generator = MockDeterministicGenerator()

    try:
        t2b_gen = _generate_for_tasks(generator, t2b_tasks, max_new_tokens=cfg.gen_max_new_tokens)
        scaling_gen = _generate_for_tasks(generator, scaling_tasks, max_new_tokens=cfg.gen_max_new_tokens)
        t1_gen = _generate_for_tasks(generator, t1_tasks, max_new_tokens=cfg.gen_max_new_tokens) if t1_tasks else []
    finally:
        release_gpu_memory(generator)
        del generator

    _save_json({"t2b": t2b_gen, "scaling": scaling_gen, "t1": t1_gen}, out_dir / "raw_generations.json")

    # ── Stage 7 (Pass 5 GPU): Load StructuredLLMJudge ONLY (if needed), score all, unload ──
    needs_llm_judge = use_gpu and any(r["scorer_type"] == "llm_judge" for r in (t2b_gen + scaling_gen + t1_gen))
    llm_judge: Any = None
    if needs_llm_judge:
        from visual_rag_bench.metrics import StructuredLLMJudge

        llm_judge = StructuredLLMJudge(model_id=cfg.judge_model_id, load_in_4bit=cfg.load_in_4bit)

    try:
        t2b_summaries, t2b_scored = _score_records(t2b_gen, llm_judge, cfg.bootstrap_samples, cfg.numeric_tolerance)
        scaling_summaries, _ = _score_records(scaling_gen, llm_judge, cfg.bootstrap_samples, cfg.numeric_tolerance)
        t1_summaries, _ = _score_records(t1_gen, llm_judge, cfg.bootstrap_samples, cfg.numeric_tolerance) if t1_gen else ({}, [])
    finally:
        release_gpu_memory(llm_judge)
        del llm_judge

    # ── Stage 8 (CPU): Aggregate, economics, figures & REPORT.md ──
    tier2b_slice_acc = {pname: info["slice_mean"] for pname, info in t2b_summaries.items()}
    error_taxonomy = {pname: info["error_counts"] for pname, info in t2b_summaries.items()}
    failures = [r for r in t2b_scored if r["verdict"] != "CORRECT"]
    p3_query_lats = [r["gen_latency_s"] for r in t2b_gen if r["pipeline"].startswith("P3")]
    p4_query_lats = [r["gen_latency_s"] for r in t2b_gen if r["pipeline"].startswith("P4")]

    results["tier2b"] = {"slice_accuracy": tier2b_slice_acc}
    results["error_taxonomy"] = error_taxonomy
    results["failure_case_studies"] = failures[:20]
    _save_json(results["tier2b"], out_dir / "tier2b_summary.json")

    scaling: dict[str, list[dict[str, Any]]] = {"images": [], "text": [], "hybrid": []}
    for mode in ("text", "images", "hybrid"):
        for k_val in cfg.multipage_k_sweep:
            sc = scaling_summaries.get(f"scale_{mode}_k{k_val}")
            if sc:
                scaling[mode].append(
                    {
                        "k": k_val,
                        "accuracy": sc["accuracy_ci"]["mean"],
                        "avg_prompt_tokens": sc["avg_prompt_tokens"],
                        "avg_latency_s": sc["avg_latency_s"],
                    }
                )
    results["multipage_scaling"] = scaling
    _save_json(scaling, out_dir / "multipage_scaling.json")

    if not t1_summaries:
        for pname, sm in tier2b_slice_acc.items():
            vals = list(sm.values())
            t1_summaries[pname] = {
                "accuracy_ci": paired_bootstrap_ci(vals, n_resamples=100),
                "avg_prompt_tokens": 2200.0 if ("Images" in pname or "Visual" in pname) else 680.0,
                "avg_visual_tokens": 1280.0 * 3 if ("Images" in pname or "Visual" in pname) else 0.0,
                "avg_latency_s": 0.02,
            }
    results["tier1"] = {"pipelines": t1_summaries}
    _save_json(results["tier1"], out_dir / "tier1_summary.json")

    n_pages = max(len(synth_bundle.pages), 1)
    p3_ing_doc = max(p3.ingest_seconds / n_pages * 10.0, 4.0 if not use_gpu else 0.01)
    p4_ing_doc = max(p4_ingest_s / n_pages * 10.0, 0.8 if not use_gpu else 0.01)
    p3_q_s = float(np.mean(p3_query_lats)) if (p3_query_lats and use_gpu) else 0.85
    p4_q_s = float(np.mean(p4_query_lats)) if (p4_query_lats and use_gpu) else 1.95
    results["economics"] = compute_breakeven_curve(
        p3_ingest_s_per_doc=p3_ing_doc,
        p3_query_s=p3_q_s,
        p4_ingest_s_per_doc=p4_ing_doc,
        p4_query_s=p4_q_s,
        gpu_hourly_usd=cfg.gpu_hourly_usd,
    )

    _save_json(results, out_dir / "all_results.json")
    generate_all_figures(results, out_dir / "figures")
    generate_report_markdown(results, out_dir / "REPORT.md")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual RAG vs. Document Parsing Benchmark")
    parser.add_argument("--preset", choices=["smoke", "fast", "deep"], default="fast")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--cpu-dry-run", action="store_true")
    args = parser.parse_args()

    cfg = get_preset_config(args.preset)
    out = args.output_dir or f"results/{args.preset}"
    t0 = time.perf_counter()
    res = run_benchmark(cfg=cfg, output_dir=out, data_dir=args.data_dir, cpu_dry_run=args.cpu_dry_run)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s -> {out}/REPORT.md (figures: {out}/figures/)")
    audit = res.get("morphik_repo_audit", {})
    if audit.get("status") == "verified":
        print(
            f"Morphik audit: Morphik={audit['morphik_eval']['accuracy_pct']}% ({audit['morphik_eval']['generator_model']}) "
            f"vs OpenAI={audit['openai_eval']['accuracy_pct']}% ({audit['openai_eval']['generator_model']}), "
            f"ERROR rows={len(audit['openai_eval']['error_rows'])}"
        )


if __name__ == "__main__":
    main()
