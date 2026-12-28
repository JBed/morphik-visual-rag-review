"""Checkpointed end-to-end benchmark runner and CLI for GPU runs & CPU dry runs."""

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
    set_seed,
)
from visual_rag_bench.datasets import (
    CorpusBundle,
    audit_morphik_repo,
    generate_synthetic_stress_suite,
    load_morphik_tier1,
    load_real_mm_rag,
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


def _evaluate_retrieval(
    retriever: Any,
    queries: list[Any],
    top_k: int = 5,
) -> dict[str, Any]:
    ndcgs, recalls, mrrs, lats = [], [], [], []
    for q in queries:
        if not q.relevant_pages:
            continue
        out = retriever.retrieve(q.question, top_k=top_k)
        keys = [it.page_key for it in out.items]
        ndcgs.append(ndcg_at_k(keys, q.relevant_pages, k=top_k))
        recalls.append(recall_at_k(keys, q.relevant_pages, k=top_k))
        mrrs.append(mrr(keys, q.relevant_pages))
        lats.append(out.latency_ms)
    return {
        "ndcg5": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "recall5": float(np.mean(recalls)) if recalls else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "p50_latency_ms": float(np.median(lats)) if lats else 0.0,
        "p95_latency_ms": float(np.percentile(lats, 95)) if lats else 0.0,
        "n_queries": len(ndcgs),
    }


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


def _evaluate_qa_pipeline(
    pipeline_name: str,
    retriever: Any,
    generator: Any,
    bundle: CorpusBundle,
    mode: str,
    top_k: int = 5,
    padding: int = 0,
    page_texts: dict[tuple[str, int], str] | None = None,
    llm_judge: Any | None = None,
    bootstrap_samples: int = 1000,
    numeric_tol: float = 0.1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run retrieval + generation + scoring over bundle.queries."""
    pmap = bundle.page_map()
    scores: list[float] = []
    slice_scores: dict[str, list[float]] = {}
    prompt_toks: list[int] = []
    visual_toks: list[int] = []
    latencies: list[float] = []
    err_counts: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    for q in bundle.queries:
        ret = retriever.retrieve(q.question, top_k=top_k)
        items = expand_with_padding(ret.items, pmap, page_texts=page_texts, padding=padding) if padding > 0 else ret.items

        texts = [it.text for it in items]
        imgs = [it.image_path for it in items]
        gen = generator.generate(q.question, texts=texts, image_paths=imgs, mode=mode)
        sc = score_answer_dispatch(
            query_scorer_type=q.scorer_type,
            pred=gen.answer,
            gold=q.answer,
            metadata=q.metadata,
            llm_judge=llm_judge,
            question=q.question,
            tol=numeric_tol,
        )
        s_val = float(sc["score"])
        scores.append(s_val)
        slice_scores.setdefault(q.slice_name, []).append(s_val)
        prompt_toks.append(gen.prompt_tokens)
        visual_toks.append(gen.visual_tokens)
        latencies.append(gen.latency_s + ret.latency_ms / 1000.0)
        et = str(sc.get("error_type", "none"))
        if et != "none":
            err_counts[et] = err_counts.get(et, 0) + 1
        records.append(
            {
                "pipeline": pipeline_name,
                "query_id": q.query_id,
                "slice": q.slice_name,
                "verdict": sc.get("verdict"),
                "score": s_val,
                "error_type": et,
                "gold": q.answer,
                "pred": gen.answer,
                "prompt_tokens": gen.prompt_tokens,
                "visual_tokens": gen.visual_tokens,
                "latency_s": round(gen.latency_s, 4),
            }
        )

    summary = {
        "accuracy_ci": paired_bootstrap_ci(scores, n_resamples=bootstrap_samples),
        "slice_mean": {k: float(np.mean(v)) for k, v in slice_scores.items()},
        "avg_prompt_tokens": float(np.mean(prompt_toks)) if prompt_toks else 0.0,
        "avg_visual_tokens": float(np.mean(visual_toks)) if visual_toks else 0.0,
        "avg_latency_s": float(np.mean(latencies)) if latencies else 0.0,
        "error_counts": err_counts,
    }
    return summary, records


def run_benchmark(
    cfg: BenchmarkConfig,
    output_dir: str | Path = "results/fast",
    data_dir: str | Path = "data",
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    """Run all benchmark stages with JSON checkpointing, plotting, and REPORT.md."""
    set_seed(cfg.seed)
    hw = detect_hardware()
    cfg = adapt_config_for_hardware(cfg, hw=hw)
    out_dir = Path(output_dir)
    data_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "metadata": {
            "preset": cfg.preset_name,
            "mode": "cpu_dry_run" if cpu_dry_run else "gpu_full",
            "hardware": hw,
            "config": cfg.to_dict(),
        }
    }

    # Stage 1: Morphik GitHub repo forensic audit (always fast & informative)
    audit = audit_morphik_repo(cache_dir=data_dir / "morphik_tier1", offline_fallback=True)
    results["morphik_repo_audit"] = audit
    _save_json(audit, out_dir / "morphik_repo_audit.json")

    # Stage 2: Tier 2b synthetic stress suite (runs 100% deterministically on CPU)
    synth_bundle = generate_synthetic_stress_suite(
        out_dir=data_dir / "synthetic_stress",
        seed=cfg.seed,
        dpi=150,
        compact=cfg.synthetic_compact,
    )

    p0 = parse_p0_naive(synth_bundle.pages)
    p1 = parse_p1_layout(synth_bundle.pages)
    p2 = parse_p2_docling(synth_bundle.pages, pdf_paths=synth_bundle.pdf_paths, cache_dir=out_dir / "cache")

    if cpu_dry_run or not hw["has_cuda"]:
        generator: Any = MockDeterministicGenerator()
        llm_judge: Any = None
        use_mock_dense = True
    else:
        generator = QwenVLGenerator(model_id=cfg.generator_model_id, max_pixels=cfg.max_pixels)
        from visual_rag_bench.metrics import StructuredLLMJudge

        llm_judge = StructuredLLMJudge(model_id=cfg.judge_model_id)
        use_mock_dense = False

    p3 = parse_p3_vlm_ingest(synth_bundle.pages, generator=generator, cache_dir=out_dir / "cache")

    bm25_p1 = BM25Retriever(synth_bundle.pages, p1.page_texts)
    dense_p0 = DenseTextRetriever(synth_bundle.pages, p0.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=use_mock_dense)
    dense_p1 = DenseTextRetriever(synth_bundle.pages, p1.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=use_mock_dense)
    dense_p2 = DenseTextRetriever(synth_bundle.pages, p2.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=use_mock_dense)
    dense_p3 = DenseTextRetriever(synth_bundle.pages, p3.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size, use_mock=use_mock_dense)

    bm25_p2 = BM25Retriever(synth_bundle.pages, p2.page_texts)
    bm25_p3 = BM25Retriever(synth_bundle.pages, p3.page_texts)

    pipelines_t2b: list[tuple[str, Any, str, dict[tuple[str, int], str]]] = [
        ("P0_Naive_PyMuPDF", dense_p0, "text", p0.page_texts),
        ("P1_Layout_Hybrid", HybridRRFRetriever([bm25_p1, dense_p1]), "text", p1.page_texts),
        ("P2_Docling_Hybrid", HybridRRFRetriever([bm25_p2, dense_p2]), "text", p2.page_texts),
        ("P3_VLM_Ingest_Hybrid", HybridRRFRetriever([bm25_p3, dense_p3]), "text", p3.page_texts),
    ]

    p4_ingest_s = 0.0
    if not cpu_dry_run and hw["has_cuda"]:
        vis_ret = VisualMultiVectorRetriever(
            synth_bundle.pages,
            model_id=cfg.colqwen_model_id,
            batch_size=cfg.visual_batch_size,
            cache_dir=out_dir / "cache",
            page_texts=p2.page_texts,
        )
        p4_ingest_s = vis_ret.ingest_seconds
        pipelines_t2b.append(("P4_ColQwen25_Images", vis_ret, "images", p2.page_texts))
        pipelines_t2b.append(
            ("P5_Hybrid_Vis+Text", HybridRRFRetriever([vis_ret, bm25_p2, dense_p2]), "hybrid", p2.page_texts)
        )
    else:
        # In CPU dry-run, approximate visual pipeline wiring to exercise full report & figures
        pipelines_t2b.append(("P4_Visual_DryRun", dense_p1, "images", p1.page_texts))
        pipelines_t2b.append(("P5_Hybrid_DryRun", HybridRRFRetriever([bm25_p2, dense_p2]), "hybrid", p2.page_texts))

    tier2b_slice_acc: dict[str, dict[str, float]] = {}
    error_taxonomy: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []
    p3_query_lats: list[float] = []
    p4_query_lats: list[float] = []

    for pname, ret, mode, ptexts in pipelines_t2b:
        summary, recs = _evaluate_qa_pipeline(
            pipeline_name=pname,
            retriever=ret,
            generator=generator,
            bundle=synth_bundle,
            mode=mode,
            top_k=cfg.default_top_k,
            page_texts=ptexts,
            llm_judge=llm_judge,
            bootstrap_samples=cfg.bootstrap_samples,
            numeric_tol=cfg.numeric_tolerance,
        )
        tier2b_slice_acc[pname] = summary["slice_mean"]
        error_taxonomy[pname] = summary["error_counts"]
        if pname.startswith("P3"):
            p3_query_lats = [r["latency_s"] for r in recs]
        if pname.startswith("P4"):
            p4_query_lats = [r["latency_s"] for r in recs]
        failures.extend([r for r in recs if r["verdict"] != "CORRECT"])

    results["tier2b"] = {"slice_accuracy": tier2b_slice_acc}
    results["error_taxonomy"] = error_taxonomy
    results["failure_case_studies"] = failures[:20]
    _save_json(results["tier2b"], out_dir / "tier2b_summary.json")

    # Multi-page k scaling curve on slice4 queries
    s4_queries = [q for q in synth_bundle.queries if q.slice_name == "multipage_scaling_split"]
    s4_bundle = CorpusBundle("slice4", synth_bundle.pages, s4_queries, synth_bundle.pdf_paths)
    scaling: dict[str, list[dict[str, Any]]] = {"images": [], "text": [], "hybrid": []}
    s4_ret = pipelines_t2b[-1][1]
    for mode in ("text", "images", "hybrid"):
        for k_val in cfg.multipage_k_sweep:
            sc, _ = _evaluate_qa_pipeline(
                f"scale_{mode}_k{k_val}",
                s4_ret,
                generator,
                s4_bundle,
                mode=mode,
                top_k=k_val,
                page_texts=p2.page_texts,
                llm_judge=llm_judge,
                bootstrap_samples=cfg.bootstrap_samples,
            )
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

    # Stage 3: Tier 1 (Morphik 3-PDF / 45-Q set) on GPU runs
    tier1_pipelines: dict[str, Any] = {}
    if not cpu_dry_run and hw["has_cuda"]:
        try:
            t1_bundle = load_morphik_tier1(
                cache_dir=data_dir / "morphik_tier1",
                dpi=cfg.tier1_render_dpi,
                max_queries=cfg.tier1_max_queries,
            )
            t1_p0 = parse_p0_naive(t1_bundle.pages)
            t1_p2 = parse_p2_docling(t1_bundle.pages, pdf_paths=t1_bundle.pdf_paths, cache_dir=out_dir / "cache_t1")
            t1_bm25 = BM25Retriever(t1_bundle.pages, t1_p2.page_texts)
            t1_dense_p0 = DenseTextRetriever(t1_bundle.pages, t1_p0.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size)
            t1_dense_p2 = DenseTextRetriever(t1_bundle.pages, t1_p2.page_texts, model_id=cfg.text_embed_model_id, batch_size=cfg.embed_batch_size)
            t1_vis = VisualMultiVectorRetriever(
                t1_bundle.pages, model_id=cfg.colqwen_model_id, batch_size=cfg.visual_batch_size,
                cache_dir=out_dir / "cache_t1", page_texts=t1_p2.page_texts,
            )

            t1_specs = [
                ("P0_Naive_k5", t1_dense_p0, "text", 5, 0, t1_p0.page_texts),
                ("P2_Docling_k5", HybridRRFRetriever([t1_bm25, t1_dense_p2]), "text", 5, 0, t1_p2.page_texts),
                ("P4_ColQwen_k5", t1_vis, "images", 5, 0, t1_p2.page_texts),
                ("P4_ColQwen_k7_pad1", t1_vis, "images", 7, 1, t1_p2.page_texts),
                ("P5_Hybrid_k5", HybridRRFRetriever([t1_vis, t1_bm25, t1_dense_p2]), "hybrid", 5, 0, t1_p2.page_texts),
            ]
            for pname, ret, mode, kv, pad, ptx in t1_specs:
                s, _ = _evaluate_qa_pipeline(
                    pname, ret, generator, t1_bundle, mode=mode, top_k=kv, padding=pad,
                    page_texts=ptx, llm_judge=llm_judge, bootstrap_samples=cfg.bootstrap_samples,
                )
                tier1_pipelines[pname] = s
        except Exception as exc:
            results["tier1_error"] = str(exc)
    else:
        # Mirror Tier 2b means in CPU dry-run so Fig 1 renders cleanly
        for pname, sm in tier2b_slice_acc.items():
            vals = list(sm.values())
            tier1_pipelines[pname] = {
                "accuracy_ci": paired_bootstrap_ci(vals, n_resamples=100),
                "avg_prompt_tokens": 2200.0 if "Images" in pname or "Visual" in pname else 680.0,
                "avg_visual_tokens": 1280.0 * 3 if "Images" in pname or "Visual" in pname else 0.0,
                "avg_latency_s": 0.02,
            }
    results["tier1"] = {"pipelines": tier1_pipelines}
    _save_json(results["tier1"], out_dir / "tier1_summary.json")

    # Stage 4: Tier 2a public ViDoRe v2 + MUVERA compression Pareto sweep
    tier2a_out: dict[str, Any] = {}
    muvera_rows: list[dict[str, Any]] = []
    if not cpu_dry_run and hw["has_cuda"]:
        for ds_id in cfg.vidore_datasets:
            try:
                v_bundle = load_vidore_v2(
                    ds_id, cache_dir=data_dir / "public_tier2",
                    max_queries=cfg.vidore_max_queries, max_corpus=cfg.vidore_max_corpus,
                )
                v_vis = VisualMultiVectorRetriever(
                    v_bundle.pages, model_id=cfg.colqwen_model_id,
                    batch_size=cfg.visual_batch_size, cache_dir=out_dir / f"cache_{v_bundle.name}",
                )
                q_embs = [v_vis.encode_query(q.question) for q in v_bundle.queries]
                q_rels = [q.relevant_pages for q in v_bundle.queries]
                p_keys = [p.page_key for p in v_bundle.pages]
                m_rows = _run_muvera_sweep_from_embs(
                    v_vis.doc_embs, q_embs, q_rels, p_keys,
                    repetitions=cfg.muvera_repetitions, simhash_dims=cfg.muvera_simhash_dims,
                    rerank_top_m=cfg.muvera_rerank_top_m,
                )
                if not muvera_rows:
                    muvera_rows = m_rows
                tier2a_out[ds_id] = {
                    "retrievers": {r["name"]: r for r in m_rows},
                }
            except Exception as exc:
                tier2a_out[ds_id] = {"error": str(exc), "retrievers": {}}
    else:
        # Synthetic multi-vector MUVERA ablation on CPU to verify real compression math & Fig 4
        rng = np.random.default_rng(cfg.seed)
        n_docs, n_q, n_tok, dim = 40, 20, 16, 64
        doc_embs = [l2_normalize(rng.standard_normal((n_tok, dim)).astype(np.float32)) for _ in range(n_docs)]
        page_keys = [(f"syn_doc_{i:02d}", 0) for i in range(n_docs)]
        q_embs = [l2_normalize(doc_embs[i][:4] + 0.25 * rng.standard_normal((4, dim)).astype(np.float32)) for i in range(n_q)]
        q_rels = [[page_keys[i]] for i in range(n_q)]
        muvera_rows = _run_muvera_sweep_from_embs(
            doc_embs, q_embs, q_rels, page_keys,
            repetitions=cfg.muvera_repetitions, simhash_dims=cfg.muvera_simhash_dims,
            rerank_top_m=cfg.muvera_rerank_top_m,
        )
    results["tier2a"] = tier2a_out
    results["muvera_ablation"] = muvera_rows
    _save_json(muvera_rows, out_dir / "muvera_ablation.json")

    # Stage 5: Economics break-even model + Figures + REPORT.md
    n_pages = max(len(synth_bundle.pages), 1)
    p3_ing_doc = max(p3.ingest_seconds / n_pages * 10.0, 4.0 if cpu_dry_run else 0.01)
    p4_ing_doc = max(p4_ingest_s / n_pages * 10.0, 0.8 if cpu_dry_run else 0.01)
    p3_q_s = float(np.mean(p3_query_lats)) if (p3_query_lats and not cpu_dry_run) else 0.85
    p4_q_s = float(np.mean(p4_query_lats)) if (p4_query_lats and not cpu_dry_run) else 1.95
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
