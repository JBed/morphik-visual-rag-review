"""Offline CPU unit & integration tests for visual_rag_bench."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from visual_rag_bench.config import adapt_config_for_hardware, get_preset_config
from visual_rag_bench.datasets.schema import DocumentPage
from visual_rag_bench.datasets.synthetic_stress import generate_synthetic_stress_suite
from visual_rag_bench.generator import compute_effective_max_pixels
from visual_rag_bench.metrics import (
    compute_breakeven_curve,
    mrr,
    ndcg_at_k,
    paired_bootstrap_ci,
    recall_at_k,
    score_exact_id,
    score_exhaustive_set,
    score_numeric,
)
from visual_rag_bench.muvera import (
    BinaryQuantizedIndex,
    MuveraIndex,
    exact_maxsim_search,
    l2_normalize,
)
from visual_rag_bench.retrievers import (
    BM25Retriever,
    DenseTextRetriever,
    HybridRRFRetriever,
    RetrievedItem,
    expand_with_padding,
)
from visual_rag_bench.runner import run_benchmark


class TestSyntheticStressSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="vrag_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generates_all_five_slices_and_valid_pdfs(self) -> None:
        import fitz

        bundle = generate_synthetic_stress_suite(out_dir=self.tmpdir, seed=42, dpi=96, compact=True)
        slices = {q.slice_name for q in bundle.queries}
        self.assertEqual(
            slices,
            {
                "visual_charts_slides",
                "lookalike_ids_skus",
                "dense_tables_footnotes",
                "multipage_scaling_split",
                "exhaustive_filter_trap",
            },
        )
        self.assertGreater(len(bundle.pages), 20)
        for doc_id, pdf_path in bundle.pdf_paths.items():
            doc = fitz.open(pdf_path)
            self.assertGreater(len(doc), 0, f"Empty PDF for {doc_id}")
            doc.close()

        # Rasterized chart page should NOT contain "Enterprise" bar numeric text labels from chart
        s1_pages = [p for p in bundle.pages if p.doc_id == "slice1_visual_charts"]
        self.assertGreaterEqual(len(s1_pages), 3)
        self.assertTrue(Path(s1_pages[0].image_path).exists())
        self.assertNotIn("Self-Serve", s1_pages[0].native_text)


class TestMuveraAndQuantization(unittest.TestCase):
    def test_binary_quantization_32x_compression(self) -> None:
        rng = np.random.default_rng(7)
        docs = [l2_normalize(rng.standard_normal((32, 128)).astype(np.float32)) for _ in range(10)]
        raw_bytes = sum(d.nbytes for d in docs)
        bq = BinaryQuantizedIndex(docs)
        ratio = raw_bytes / bq.total_bytes
        self.assertAlmostEqual(ratio, 32.0, delta=0.5)

    def test_muvera_fde_recall_and_rerank_recovery(self) -> None:
        rng = np.random.default_rng(123)
        docs = [l2_normalize(rng.standard_normal((24, 64)).astype(np.float32)) for _ in range(30)]
        m_idx = MuveraIndex(docs, num_repetitions=12, simhash_dim=3, keep_raw_for_rerank=True, seed=123)
        hits_fde = 0
        hits_rerank = 0
        for target_idx in range(12):
            q = l2_normalize(docs[target_idx][:4] + 0.15 * rng.standard_normal((4, 64)).astype(np.float32))
            exact_top1 = exact_maxsim_search(q, docs, top_k=1)[0][0][0]
            fde_top5 = [i for i, _ in m_idx.search(q, top_k=5, rerank_top_m=0)[0]]
            rerank_top1 = m_idx.search(q, top_k=1, rerank_top_m=10)[0][0][0]
            if target_idx in fde_top5:
                hits_fde += 1
            if rerank_top1 == exact_top1:
                hits_rerank += 1
        self.assertGreaterEqual(hits_fde, 9)
        self.assertGreaterEqual(hits_rerank, 10)


class TestRetrieversAndPadding(unittest.TestCase):
    def test_bm25_distinguishes_lookalike_ids(self) -> None:
        pages = [
            DocumentPage("d0", 0, "", "SKU-0O1lI-842 costs $120.00", "SKU-0O1lI-842 costs $120.00", 100, 100),
            DocumentPage("d1", 0, "", "SKU-O01Il-842 costs $999.00", "SKU-O01Il-842 costs $999.00", 100, 100),
            DocumentPage("d2", 0, "", "SKU-0011I-842 costs $555.00", "SKU-0011I-842 costs $555.00", 100, 100),
        ]
        ptexts = {p.page_key: p.native_text for p in pages}
        ret = BM25Retriever(pages, ptexts)
        out = ret.retrieve("What is the price of SKU-O01Il-842?", top_k=1)
        self.assertEqual(out.items[0].doc_id, "d1")

    def test_rrf_and_padding_bounds(self) -> None:
        pages = [DocumentPage("doc", i, f"p{i}.png", f"text {i}", f"text {i}", 100, 100) for i in range(4)]
        pmap = {p.page_key: p for p in pages}
        items = [RetrievedItem("doc", 0, 1.0, "text 0", "p0.png")]
        padded = expand_with_padding(items, pmap, padding=1)
        self.assertEqual({it.page_idx for it in padded}, {0, 1})

        bm25 = BM25Retriever(pages, {p.page_key: p.native_text for p in pages})
        rrf = HybridRRFRetriever([bm25, bm25], weights=[1.0, 1.0])
        res = rrf.retrieve("text 2", top_k=2)
        self.assertEqual(res.items[0].page_idx, 2)


class TestMetricsAndScorers(unittest.TestCase):
    def test_retrieval_metrics_and_bootstrap(self) -> None:
        rel = [("a", 0), ("b", 0)]
        ret = [("a", 0), ("x", 0), ("b", 0)]
        self.assertAlmostEqual(recall_at_k(ret, rel, k=3), 1.0)
        self.assertAlmostEqual(mrr(ret, rel), 1.0)
        self.assertGreater(ndcg_at_k(ret, rel, k=3), 0.8)

        ci = paired_bootstrap_ci([1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], n_resamples=300)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertGreaterEqual(ci["ci_high"], ci["mean"])
        self.assertIn("diff_mean", ci)

    def test_deterministic_scorers(self) -> None:
        self.assertEqual(score_exact_id("Answer: SKU-0O1lI-842.", "SKU-0O1lI-842")["verdict"], "CORRECT")
        self.assertEqual(score_exact_id("Answer: SKU-O01Il-842.", "SKU-0O1lI-842")["verdict"], "INCORRECT")
        self.assertEqual(score_numeric("Revenue was $42.54M", "42.5", tol=0.1)["verdict"], "CORRECT")
        self.assertEqual(score_numeric("Revenue was $43.2M", "42.5", tol=0.1)["verdict"], "INCORRECT")
        ex = score_exhaustive_set("IDs: CTR-2025-01, CTR-2025-03 | Sum: $50,000", ["CTR-2025-01", "CTR-2025-03"], 50000)
        self.assertEqual(ex["verdict"], "CORRECT")

    def test_breakeven_curve(self) -> None:
        econ = compute_breakeven_curve(
            p3_ingest_s_per_doc=10.0,
            p3_query_s=0.5,
            p4_ingest_s_per_doc=2.0,
            p4_query_s=1.5,
        )
        self.assertAlmostEqual(econ["breakeven_queries_per_doc"], 8.0, places=2)


class TestVramOptimizations(unittest.TestCase):
    def test_adapt_config_l4_22gb_vs_a100_80gb(self) -> None:
        base = get_preset_config("fast")
        l4 = adapt_config_for_hardware(base, hw={"has_cuda": True, "vram_gb": 22.0})
        a100 = adapt_config_for_hardware(base, hw={"has_cuda": True, "vram_gb": 80.0})
        self.assertTrue(l4.load_in_4bit)
        self.assertEqual(l4.max_pixels, 512 * 28 * 28)
        self.assertEqual(l4.visual_batch_size, 2)
        self.assertEqual(l4.max_images_per_prompt, 12)
        self.assertFalse(a100.load_in_4bit)
        self.assertEqual(a100.visual_batch_size, 16)

    def test_dynamic_max_pixels_scaling(self) -> None:
        base = 512 * 28 * 28
        self.assertEqual(compute_effective_max_pixels(base, 3), base)
        self.assertEqual(compute_effective_max_pixels(base, 5), base)
        scaled_10 = compute_effective_max_pixels(base, 10)
        self.assertLess(scaled_10, base)
        self.assertGreaterEqual(scaled_10, 224 * 28 * 28)

    def test_dense_shared_model_and_unload_cache(self) -> None:
        pages = [
            DocumentPage("d0", 0, "", "alpha beta gamma", "alpha beta gamma", 100, 100),
            DocumentPage("d1", 0, "", "delta epsilon zeta", "delta epsilon zeta", 100, 100),
        ]
        ptexts = {p.page_key: p.native_text for p in pages}

        class _FakeEncoder:
            def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True):
                out = np.zeros((len(texts), 2), dtype=np.float32)
                for i, t in enumerate(texts):
                    out[i, 0] = 1.0 if "alpha" in t else 0.0
                    out[i, 1] = 1.0 if "delta" in t else 0.0
                return out

        shared = _FakeEncoder()
        ret = DenseTextRetriever(pages, ptexts, use_mock=False, shared_model=shared)
        ret.precompute_query_embeddings(["find delta"])
        ret.unload()
        self.assertIsNone(ret.model)
        out = ret.retrieve("find delta", top_k=1)
        self.assertEqual(out.items[0].doc_id, "d1")


class TestEndToEndCpuDryRun(unittest.TestCase):
    def test_smoke_cpu_dry_run_generates_report_and_figures(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="vrag_e2e_"))
        try:
            cfg = get_preset_config("smoke", bootstrap_samples=50)
            out_dir = tmp / "results"
            run_benchmark(cfg=cfg, output_dir=out_dir, data_dir=tmp / "data", cpu_dry_run=True)
            self.assertTrue((out_dir / "REPORT.md").exists())
            self.assertGreater((out_dir / "REPORT.md").stat().st_size, 400)
            for fig_name in (
                "fig1_morphik_audit_comparison.png",
                "fig2_slice_heatmap.png",
                "fig3_multipage_scaling.png",
                "fig4_muvera_pareto.png",
                "fig5_error_taxonomy.png",
                "fig6_cost_breakeven.png",
            ):
                p = out_dir / "figures" / fig_name
                self.assertTrue(p.exists(), f"Missing {fig_name}")
                self.assertGreater(p.stat().st_size, 5000, f"Figure too small: {fig_name}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
