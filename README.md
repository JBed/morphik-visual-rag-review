# Visual RAG vs. Document Parsing Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JBed/morphik-visual-rag-review/blob/main/visual_rag_benchmark_colab.ipynb)

Reproducible, **100% open-weights** empirical audit of Morphik's blog post [*“Don't bother parsing: Just use images for RAG”*](https://dev.morphik.ai/blog/stop-parsing-docs) and its [Hacker News discussion](https://news.ycombinator.com/item?id=44637715).

See [notes.md](notes.md) for the qualitative & forensic critique that motivated this benchmark.

## What This Measures

1. **Forensic Audit of Morphik's Published Repo (`morphik_tier1.py`):** Programmatically verifies Morphik's own evaluation CSVs & scripts (`o4-mini` vs. `gpt-4.1`, `k=7, padding=1` up to 21 pages/query, `evaluate.py` docstring vs. `o3` `max_completion_tokens=2000` causing row #34 `ERROR`, missing 72% LangChain baseline).
2. **Tier 1 (Controlled Apples-to-Apples):** Runs all pipelines on Morphik's exact 3 PDFs (`jpm_midyear.pdf`, `nvidia_10q.pdf`, `palantir_q1_investor_presentation.pdf`) and 45 TLDC financial questions using the **exact same generator** (`Qwen/Qwen2.5-VL-7B-Instruct`), plus `k=5` vs. `k=7, padding=1` ablations.
3. **Tier 2a (Public Visual-RAG Benchmarks):** Evaluates `vidore/economics_reports_v2` (+ `esg_reports_v2` in `deep`) and `ibm-research/REAL-MM-RAG_FinSlides`/`FinReport` with proper `nDCG@5`, `Recall@5`, and `MRR`.
4. **Tier 2b (5-Slice Synthetic Diagnostic Stress PDFs):** Real PDFs generated deterministically on CPU with exact ground truth:
   - `visual_charts_slides` *(Images' home turf)*: multi-column KPI slides + rasterized charts absent from raw PDF text.
   - `lookalike_ids_skus` *(Glyph ambiguity)*: `0`/`O` and `1`/`l`/`I` serial IDs and SKUs in native PDF text.
   - `dense_tables_footnotes` *(Resolution limit)*: 10-col × 28-row 6.5–7pt tables with tiny superscript footnote overrides.
   - `multipage_scaling_split` *(>5-page scaling & split tables)*: 20-page ledger swept across `k ∈ {1, 3, 5, 10, 15}` retrieved pages.
   - `exhaustive_filter_trap` *("All contracts > $10K")*: 12 separate 2-page vendor contracts testing top-*k* completeness.
5. **MUVERA FDE & Binary Quantization Compression Sweep:** Exact MaxSim vs. 1-bit Hamming MaxSim vs. MUVERA SimHash FDE (+ optional top-`M` exact rerank), reporting `nDCG@5`, p50 latency (ms), and index size (MB / 1,000 pages).
6. **Compute Break-Even Economics:** Measures ingest time + per-query latency/tokens to plot the exact query-reuse break-even between `P3` (VLM-parse-at-ingest once) and `P4` (image-per-query).

## Directory Layout

```text
morphik-visual-rag-review/
├── notes.md                          # Qualitative + forensic review of blog & HN thread
├── visual_rag_benchmark_colab.ipynb  # 1-click Colab A100 / RTX 6000 orchestration notebook
├── pyproject.toml                    # Core CPU deps + optional [gpu] and [dev] extras
├── requirements.txt                  # Colab GPU install list
├── visual_rag_bench/
│   ├── config.py                     # Presets (smoke/fast/deep), hardware auto-batching
│   ├── datasets/
│   │   ├── schema.py                 # DocumentPage, EvalQuery, CorpusBundle, PDF renderer
│   │   ├── morphik_tier1.py          # Cached 3-PDF / 45-Q loader + forensic repo auditor
│   │   ├── public_tier2.py           # ViDoRe v2 + IBM REAL-MM-RAG loaders
│   │   └── synthetic_stress.py       # 5-slice ReportLab + Matplotlib PDF stress generator
│   ├── parsers.py                    # P0 Naive, P1 Layout, P2 Docling, P3 VLM-at-Ingest
│   ├── muvera.py                     # Exact MaxSim, Binary Quantization, MUVERA FDE
│   ├── retrievers.py                 # BM25 (ID-preserving), BGE-M3, RRF Hybrid, ColPali/ColQwen2.5
│   ├── generator.py                  # Unified Qwen2.5-VL generator + CPU mock
│   ├── metrics.py                    # nDCG@5/Recall/MRR, paired bootstrap CIs, scorers, LLM judge, cost model
│   ├── runner.py                     # Checkpointed orchestrator + CLI (--cpu-dry-run)
│   ├── plotting.py                   # Figures 1–6 (PNG)
│   └── reporting.py                  # Auto-generated REPORT.md
└── tests/
    └── test_visual_rag_bench.py      # Offline CPU unittest suite
```

## Quick Start

### 1. Local CPU Verification (No GPU Required)

```bash
uv run --with numpy --with scipy --with matplotlib --with pillow --with pymupdf \
  --with rank-bm25 --with reportlab --with pandas --with tqdm \
  python -m unittest discover -s tests -v
```

### 2. Local CPU Dry Run (Real Forensic Audit + Real Synthetic PDFs + All 6 Figures)

```bash
uv run --with numpy --with scipy --with matplotlib --with pillow --with pymupdf \
  --with rank-bm25 --with reportlab --with pandas --with tqdm \
  python -m visual_rag_bench.runner --preset smoke --cpu-dry-run --output-dir results/cpu_dry_run
```

### 3. Full Open-Weights GPU Run on Google Colab (A100 80 GB / RTX 6000)

1. Upload/open `visual_rag_benchmark_colab.ipynb` in Google Colab and choose **A100** or **RTX 6000**.
2. Set `PRESET = "fast"` (or `"smoke"` for a quick 3–5 min sanity check, `"deep"` for the full sweep).
3. Click **Runtime → Run all** — outputs `results/<preset>/REPORT.md`, `figures/fig1..fig6.png`, and a downloadable zip archive.
