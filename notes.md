# Review: Morphik's "Don't bother parsing: Just use images for RAG"

- **Blog post:** https://dev.morphik.ai/blog/stop-parsing-docs (July 21, 2025)
- **Hacker News thread:** https://news.ycombinator.com/item?id=44637715 (328 points, 72 comments)
- **Benchmark repo audited:** https://github.com/morphik-org/morphik-core/tree/main/evaluations/custom_eval

## Summary of the Blog's Thesis

Morphik argues that traditional OCR + layout detection + reading-order + captioning + chunking + embedding pipelines are fragile and lose visual/spatial meaning. Instead, they recommend treating PDF pages as images end-to-end:

- **Retrieval:** ColPali (`SigLIP-So400m` + `PaliGemma-3B` late interaction over page patches)
- **Scaling:** MUVERA fixed-dimensional encodings + Turbopuffer vector search (claiming query latency dropped from 3–4s to 30ms)
- **Claimed results:** 95.56% (43/45) on a custom TLDC financial QA set vs. 72% (custom LangChain + `text-embedding-large`), 67% (other end-to-end providers), and 13.33% (6/45, OpenAI file search); 81.3% vs. 67.0% nDCG@5 on ViDoRe.

## Main Hacker News Critiques

1. **Multi-image context degradation & token cost (`serjester`, `themanmaran`):**
   - Vision tokens cost ~3–5× more than raw text tokens at legible resolution (`1536×2048`), increasing inference cost and latency (plus image download overhead).
   - Accuracy drops sharply beyond ~5 images per prompt compared to OCR/text-first pipelines, because long-context recall over images is much weaker than over text.
2. **Conflating parsing with retrieval (`freezed8`, LlamaIndex CEO):**
   - Document parsing produces structured representations (Markdown/JSON/schema) used far beyond RAG.
   - ColPali handles visual retrieval, not structured parsing, and screenshotting lacks metadata like confidence scores and bounding boxes out of the box.
3. **Ambiguous glyphs & silent hallucinations (`ashishb`, `llm_nerd`, `joegibbs`, `anshumankmr`):**
   - Rendering digital PDFs to images discards the ground-truth text layer and collapses visually identical characters (`0`/`O`, `1`/`l`/`I` in serial numbers, IDs, SKUs).
   - Visual models still make transcription errors—and worse, VLMs invent plausible-sounding numbers/text silently when zoomed out or blurry (`joegibbs`'s screenshot test), rather than visibly garbling them.
4. **Loss of lexical / exact-match search (`budududuroiu`):**
   - Pure visual vector retrieval loses BM25/TF-IDF and full-text search, which remain stronger for exact terms, part numbers, clauses, and rare identifiers.
5. **Unsubstantiated latency & hidden storage complexity (`jamesblonde`, `etk934`):**
   - MUVERA's paper reported ~90% latency reduction; the blog claims ~99% (3–4s → 30ms) without reporting recall trade-offs or storage overhead.
   - In replies, co-founder `ArnavAgrawal03` reveals the production setup actually stores `.npy` multivectors in S3 Express, runs Turbopuffer for vector search/filtering, pre-warms namespaces, prefetches vectors, and uses multivector ColPali for reranking.
6. **Heavy SaaS marketing / AI-style prose (`urbandw311er`, `CaptainFever`, `commanderkeen08`):**
   - Overuse of "beautiful/elegant" framing and LLM-esque tropes ("doesn't just X, it Y") reads more like product marketing than balanced engineering analysis.

## Additional Issues Missed (or Barely Touched) on HN

### Benchmark & Repo Audit Findings

1. **Confounded generator models (`o4-mini` vs. `gpt-4.1`):**
   - `morphik_eval.py` configures `"llm_config": {"model": "o4-mini"}` (a reasoning model).
   - `openai_eval.py` uses `model="gpt-4.1"` (non-reasoning, mislabeled `"OpenAI GPT-4"` in `README.md`) via the Assistants API on multi-step financial math and false-premise questions.
   - That alone accounts for a huge portion of the gap, independent of image vs. text retrieval.
2. **Tiny corpus + `k=7, padding=1` contradicting their own HN claim:**
   - The benchmark has only **3 PDFs** (`nvidia_10q.pdf`, `palantir_q1_investor_presentation`, `jpm_midyear.pdf`).
   - `morphik_eval.py` retrieves with `k=7, padding=1` (up to ~21 pages of context per query)—even though co-founder `ArnavAgrawal03` dismissed multi-page image degradation on HN by saying *"over 5 pages of context is overkill."*
3. **Missing claimed baselines:**
   - The blog cites 72% for a *"carefully optimized custom LangChain pipeline with semantic chunking and OpenAI's text-embedding-large"* and ~67% for *"other end-to-end providers."* Neither scripts, configs, nor output CSVs for those baselines appear in `evaluations/custom_eval/`.
4. **Buggy LLM-as-a-judge script (`evaluate.py`):**
   - The docstring says `o4-mini-high`, while the code calls `model="o3"` with `max_completion_tokens=2000`.
   - That cap triggered a `400 invalid_request_error` (`max_tokens` or model output limit reached) on row #34 of `openai_evaluation.csv`, which was recorded as `ERROR` and folded into OpenAI's headline failure count (`6/45 = 13.33%`).
   - Binary 0/1 scoring also conflates retrieval failures with reasoning/arithmetic failures.
5. **ViDoRe attribution sleight-of-hand:**
   - The blog writes *"our approach achieves 81.3% nDCG@5 compared to 67.0% for traditional parsing methods."*
   - Those exact numbers come straight from the original ColPali paper (uncompressed multi-vector ColPali vs. Unstructured + Captioning + BGE-M3), **not** Morphik's production MUVERA + binary quantization + Turbopuffer pipeline. No recall or accuracy ablation is provided for MUVERA compression.

### Architectural, Framing & Enterprise Gaps

6. **Strawmanning modern parsing:**
   - The blog calls a multi-column, graphically laid-out Palantir KPI slide *"a very simple all text page"* and pits ColPali against a brittle legacy OCR + naive chunking stack, ignoring modern VLM-at-ingest parsers (Docling, MinerU, Marker, Mistral OCR, Gemini Flash PDF-to-Markdown, Reducto) that parse layouts, tables, and charts accurately once at ingest.
7. **Exhaustive / aggregation query anti-pattern:**
   - The blog advertises queries like *"show me all contracts with penalty clauses over $10K."* Top-*k* visual RAG cannot reliably answer exhaustive filtering or aggregation queries; those require structured extraction into a database/index.
8. **Encoder resolution, cross-page splits & non-paginated formats:**
   - ColPali's `SigLIP`/`PaliGemma` encoder downscales full pages into fixed patches, blurring dense 10-K tables, small footnotes, wide spreadsheets, and CAD/schematics at retrieval time.
   - Per-page images break tables, paragraphs, and legal clauses that span page breaks.
   - Non-paginated formats (Excel formulas, HTML, tracked changes in DOCX, source code) lose non-visual structure when flattened to screenshots.
9. **Enterprise governance & operational gaps:**
   - Whole-page images break deterministic PII/DLP redaction (unrelated sensitive content on the same page gets sent to the VLM).
   - No exact character/span citations or deterministic text highlighting.
   - Opens a visual/typographic prompt-injection surface (tiny/low-contrast injected text rendered directly into the page image).
   - Harder versioning, diffing, and deduplication compared to normalized text/JSON.
10. **Shifted cost & hidden complexity:**
    - Trading ingest-time parsing for per-query vision tokens loses on unit economics whenever documents are queried repeatedly.
    - Their actual production stack (ColPali + MUVERA + Turbopuffer + S3 Express `.npy` + namespace pre-warming + reranking + a *"small LLM conversion layer"* for >5 pages) is no simpler than a modern hybrid parsing pipeline.

## Bottom Line

There is a real core insight: for visually dense, standalone artifacts (investor slides, charts, diagrams, scans), preserving the page image is hugely valuable—and keeping images available at **generation time** (or using a hybrid text + visual index) beats throwing them away after OCR.

As framed, however, the post overclaims by treating visual retrieval as a universal replacement for parsing, relies on a heavily confounded and incomplete benchmark, blurs upstream research numbers with its own compressed production stack, and glosses over enterprise retrieval/governance constraints.
