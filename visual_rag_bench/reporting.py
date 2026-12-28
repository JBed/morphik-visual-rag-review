"""Auto-generator for results/<preset>/REPORT.md summarizing empirical findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_report_markdown(
    results: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Write a transparent, blog-ready Markdown report comparing claims vs. reality."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = results.get("metadata", {})
    hw = meta.get("hardware", {})
    audit = results.get("morphik_repo_audit", {})
    claims = audit.get("blog_claims", {})
    tier1 = results.get("tier1", {})
    tier2a = results.get("tier2a", {})
    tier2b = results.get("tier2b", {})
    muvera_rows = results.get("muvera_ablation", [])
    econ = results.get("economics", {})
    cases = results.get("failure_case_studies", [])

    lines: list[str] = [
        "# Visual RAG vs. Document Parsing — Empirical Audit Report",
        "",
        f"- **Preset:** `{meta.get('preset', 'unknown')}` | **Mode:** `{meta.get('mode', 'unknown')}`",
        f"- **Hardware:** `{hw.get('device_name', 'CPU')}` ({hw.get('vram_gb', 0)} GB VRAM, `{hw.get('dtype', 'float32')}`)",
        f"- **Blog Audited:** https://dev.morphik.ai/blog/stop-parsing-docs (July 21, 2025)",
        "",
        "## 1. Forensic Audit of Morphik's Published Benchmark Repo",
        "",
    ]

    if audit.get("status") == "verified":
        me = audit["morphik_eval"]
        oe = audit["openai_eval"]
        js = audit["judge_script"]
        mb = audit["missing_baselines"]
        lines.extend(
            [
                "| Check | Finding (Verified from `morphik-org/morphik-core`) |",
                "| :--- | :--- |",
                f"| Morphik score | **{me['accuracy_pct']}%** ({me['judgments'].get('CORRECT', 0)}/{me['total']}) using **`{me['generator_model']}`** |",
                f"| OpenAI score | **{oe['accuracy_pct']}%** ({oe['judgments'].get('CORRECT', 0)}/{oe['total']}) using **`{oe['generator_model']}`** (README says `OpenAI GPT-4`: `{oe['readme_mentions_gpt4']}`) |",
                f"| Retrieval context | `k={me['retrieval_k']}, padding={me['retrieval_padding']}` (up to **{me['max_pages_per_query']} pages/query**) |",
                f"| Judge script (`evaluate.py`) | Docstring says `o4-mini-high`: `{js['docstring_mentions_o4_mini_high']}`, actual model: **`{js['actual_model']}`**, `max_completion_tokens={js['max_completion_tokens']}` |",
                f"| Judge `ERROR` rows in OpenAI CSV | **{len(oe['error_rows'])}** (row {[r['row_idx'] for r in oe['error_rows']]} hit token limit and counted as failure) |",
                f"| Claimed LangChain baseline (72%) in repo? | **`{mb['has_langchain_baseline_in_repo']}`** |",
                "",
            ]
        )
    else:
        lines.extend([f"> Repo audit skipped/offline: `{audit.get('error', 'unknown')}`", ""])

    lines.extend(
        [
            "## 2. Claim vs. Reality — Tier 1 (Morphik's 3-PDF / 45-Q Set, Same Generator)",
            "",
            "| Pipeline | Accuracy (95% Bootstrap CI) | Avg Prompt Tokens | Visual Tokens | Avg Latency (s) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| *Morphik Blog Claim: Morphik (`o4-mini`)* | *{claims.get('morphik_custom_eval_acc', 95.56)}%* | *not reported* | *not reported* | *not reported* |",
            f"| *Morphik Blog Claim: OpenAI (`gpt-4.1`)* | *{claims.get('openai_file_search_acc', 13.33)}%* | *not reported* | *not reported* | *not reported* |",
        ]
    )
    for name, info in tier1.get("pipelines", {}).items():
        ci = info.get("accuracy_ci", {})
        lines.append(
            f"| `{name}` | **{ci.get('mean', 0)*100:.1f}%** [{ci.get('ci_low', 0)*100:.1f}%, {ci.get('ci_high', 0)*100:.1f}%] "
            f"| {info.get('avg_prompt_tokens', 0):.0f} | {info.get('avg_visual_tokens', 0):.0f} | {info.get('avg_latency_s', 0):.2f} |"
        )
    lines.extend(["", "![Fig 1](figures/fig1_morphik_audit_comparison.png)", ""])

    # Tier 2b heatmap table
    lines.extend(["## 3. Tier 2b: Where Images Win vs. Where Images Fail (5 Synthetic Slices)", ""])
    slice_mat = tier2b.get("slice_accuracy", {})
    if slice_mat:
        slices = sorted({s for row in slice_mat.values() for s in row.keys()})
        lines.append("| Pipeline | " + " | ".join(f"`{s}`" for s in slices) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(slices)) + " |")
        for pname, row in slice_mat.items():
            cells = " | ".join(f"{float(row.get(s, 0.0))*100:.0f}%" for s in slices)
            lines.append(f"| `{pname}` | {cells} |")
        lines.append("")
    lines.extend(["![Fig 2](figures/fig2_slice_heatmap.png)", ""])

    # Multi-page scaling
    lines.extend(
        [
            "## 4. Multi-Page Context Scaling (>5 Pages Ablation)",
            "",
            "![Fig 3](figures/fig3_multipage_scaling.png)",
            "",
        ]
    )

    # MUVERA Pareto table
    lines.extend(
        [
            "## 5. MUVERA FDE & Binary Quantization Trade-offs",
            "",
            "| Index Backend | nDCG@5 | Recall@5 | MRR | p50 Latency (ms) | Index MB / 1k pages |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in muvera_rows:
        lines.append(
            f"| `{row['name']}` | {row['ndcg5']*100:.2f}% | {row['recall5']*100:.2f}% | "
            f"{row['mrr']*100:.2f}% | {row['p50_latency_ms']:.2f} | {row['mb_per_1k_pages']:.1f} |"
        )
    lines.extend(["", "![Fig 4](figures/fig4_muvera_pareto.png)", ""])

    # Tier 2a summary
    if tier2a:
        lines.extend(["## 6. Tier 2a: Public Visual-RAG Retrieval Summary", ""])
        for ds_name, info in tier2a.items():
            lines.append(f"### `{ds_name}`")
            lines.append("| Retriever | nDCG@5 | Recall@5 | MRR | p50 Latency (ms) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for rname, rvals in info.get("retrievers", {}).items():
                lines.append(
                    f"| `{rname}` | {rvals['ndcg5']*100:.2f}% | {rvals['recall5']*100:.2f}% | "
                    f"{rvals['mrr']*100:.2f}% | {rvals['p50_latency_ms']:.2f} |"
                )
            lines.append("")

    # Error taxonomy & economics
    lines.extend(
        [
            "## 7. Error Taxonomy & Compute Break-Even Economics",
            "",
            "![Fig 5](figures/fig5_error_taxonomy.png)",
            "",
            f"- **P3 (VLM-Parse-at-Ingest)** ingest: `{econ.get('p3_ingest_s_per_doc', 0):.2f} s/doc`, query: `{econ.get('p3_query_s', 0):.3f} s/query`",
            f"- **P4 (Visual RAG ColPali/ColQwen)** ingest: `{econ.get('p4_ingest_s_per_doc', 0):.2f} s/doc`, query: `{econ.get('p4_query_s', 0):.3f} s/query`",
            f"- **Measured break-even:** **`{econ.get('breakeven_queries_per_doc', 'N/A')}` queries/document**",
            "",
            "![Fig 6](figures/fig6_cost_breakeven.png)",
            "",
        ]
    )

    if cases:
        lines.extend(["## 8. Sample Failure Case Studies", ""])
        for c in cases[:8]:
            lines.extend(
                [
                    f"- **`{c.get('pipeline')}` / `{c.get('query_id')}` (`{c.get('error_type')}`):** "
                    f"Gold=`{str(c.get('gold', ''))[:80]}` | Pred=`{str(c.get('pred', ''))[:120]}`",
                ]
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
