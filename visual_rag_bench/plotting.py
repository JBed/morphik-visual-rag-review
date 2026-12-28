"""Publication-quality matplotlib figures (Figures 1–6) for REPORT.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def plot_fig1_morphik_audit(
    tier1_summary: dict[str, Any],
    morphik_claims: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 1: Morphik's published claims vs. controlled apples-to-apples Tier 1 results."""
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=200)

    labels: list[str] = []
    values: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    colors_list: list[str] = []

    # Morphik claimed bars
    claimed = [
        ("Morphik Blog:\nMorphik (o4-mini)", float(morphik_claims.get("morphik_custom_eval_acc", 95.56))),
        ("Morphik Blog:\nLangChain*", float(morphik_claims.get("langchain_custom_eval_acc", 72.0))),
        ("Morphik Blog:\nOpenAI (gpt-4.1)", float(morphik_claims.get("openai_file_search_acc", 13.33))),
    ]
    for lbl, val in claimed:
        labels.append(lbl)
        values.append(val)
        err_lo.append(0.0)
        err_hi.append(0.0)
        colors_list.append("#94a3b8")

    # Controlled empirical bars
    for name, info in tier1_summary.get("pipelines", {}).items():
        acc_ci = info.get("accuracy_ci", {})
        mean = float(acc_ci.get("mean", 0.0)) * 100.0
        lo = float(acc_ci.get("ci_low", 0.0)) * 100.0
        hi = float(acc_ci.get("ci_high", 0.0)) * 100.0
        labels.append(name.replace("_", "\n"))
        values.append(mean)
        err_lo.append(max(0.0, mean - lo))
        err_hi.append(max(0.0, hi - mean))
        colors_list.append("#2563eb" if ("P4" in name or "P5" in name) else "#f97316")

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors_list, width=0.66, edgecolor="#1e293b", linewidth=0.5)
    ax.errorbar(
        x, values, yerr=[err_lo, err_hi], fmt="none", ecolor="#0f172a", capsize=3.5, linewidth=1.1
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Fig 1: Morphik Blog Claims vs. Controlled Same-Generator Tier 1 Audit", fontweight="bold")

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    return out_path


def plot_fig2_slice_heatmap(
    tier2b_summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 2: Pipeline x Diagnostic Stress-Slice accuracy heatmap."""
    _style()
    slice_matrix = tier2b_summary.get("slice_accuracy", {})
    if not slice_matrix:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
        ax.text(0.5, 0.5, "No Tier 2b slice data available", ha="center", va="center")
        fig.savefig(str(out_path), dpi=200)
        plt.close(fig)
        return out_path

    pipelines = list(slice_matrix.keys())
    slices = sorted({s for row in slice_matrix.values() for s in row.keys()})
    mat = np.array([[float(slice_matrix[p].get(s, 0.0)) * 100.0 for s in slices] for p in pipelines])

    fig, ax = plt.subplots(figsize=(9.6, max(4.2, 0.65 * len(pipelines) + 1.8)), dpi=200)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(slices)))
    ax.set_xticklabels([s.replace("_", "\n") for s in slices], fontsize=8.5)
    ax.set_yticks(np.arange(len(pipelines)))
    ax.set_yticklabels(pipelines, fontsize=9)
    ax.set_title("Fig 2: Accuracy (%) by Pipeline × Diagnostic Stress Slice", fontweight="bold")

    for i in range(len(pipelines)):
        for j in range(len(slices)):
            val = mat[i, j]
            txt_color = "white" if (val < 30 or val > 85) else "#0f172a"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Accuracy / Score (%)")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    return out_path


def plot_fig3_multipage_scaling(
    scaling_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 3: Accuracy, prompt tokens, and latency vs. retrieved page count k."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=200)
    colors_map = {"images": "#2563eb", "text": "#f97316", "hybrid": "#16a34a"}

    for mode, rows in scaling_data.items():
        if not rows:
            continue
        ks = [r["k"] for r in rows]
        accs = [r["accuracy"] * 100.0 for r in rows]
        toks = [r["avg_prompt_tokens"] for r in rows]
        lats = [r["avg_latency_s"] for r in rows]
        c = colors_map.get(mode, "#64748b")
        axes[0].plot(ks, accs, marker="o", linewidth=2, color=c, label=mode.capitalize())
        axes[1].plot(ks, toks, marker="o", linewidth=2, color=c, label=mode.capitalize())
        axes[2].plot(ks, lats, marker="o", linewidth=2, color=c, label=mode.capitalize())

    axes[0].set_title("Accuracy vs. Context Pages (k)", fontweight="bold")
    axes[0].set_xlabel("Retrieved Pages (k)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(-5, 105)

    axes[1].set_title("Prompt Tokens vs. Pages (k)", fontweight="bold")
    axes[1].set_xlabel("Retrieved Pages (k)")
    axes[1].set_ylabel("Avg Prompt Tokens")

    axes[2].set_title("Generation Latency vs. Pages (k)", fontweight="bold")
    axes[2].set_xlabel("Retrieved Pages (k)")
    axes[2].set_ylabel("Avg Latency (s)")

    for ax in axes:
        ax.legend(fontsize=8)

    fig.suptitle("Fig 3: Multi-Page Context Scaling (>5 Pages Ablation)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_muvera_pareto(
    muvera_rows: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Fig 4: MUVERA / Binary Quantization Pareto frontier (Latency & Memory vs. nDCG@5)."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=200)

    if not muvera_rows:
        for ax in axes:
            ax.text(0.5, 0.5, "No MUVERA ablation data", ha="center", va="center")
        fig.savefig(str(out_path), dpi=200)
        plt.close(fig)
        return out_path

    for row in muvera_rows:
        label = row["name"]
        ndcg = float(row["ndcg5"]) * 100.0
        lat = float(row["p50_latency_ms"])
        mem = float(row["mb_per_1k_pages"])
        color = "#dc2626" if "exact" in label.lower() else ("#f59e0b" if "binary" in label.lower() else "#2563eb")
        marker = "s" if "rerank" in label.lower() else "o"
        axes[0].scatter(lat, ndcg, s=90, color=color, marker=marker, edgecolors="#0f172a", zorder=4)
        axes[0].annotate(label, (lat, ndcg), xytext=(5, 4), textcoords="offset points", fontsize=7)
        axes[1].scatter(mem, ndcg, s=90, color=color, marker=marker, edgecolors="#0f172a", zorder=4)
        axes[1].annotate(label, (mem, ndcg), xytext=(5, 4), textcoords="offset points", fontsize=7)

    axes[0].set_title("Latency (p50 ms) vs. nDCG@5", fontweight="bold")
    axes[0].set_xlabel("Query Latency p50 (ms)")
    axes[0].set_ylabel("nDCG@5 (%)")

    axes[1].set_title("Index Memory (MB / 1k pages) vs. nDCG@5", fontweight="bold")
    axes[1].set_xlabel("Index Size (MB / 1,000 pages)")
    axes[1].set_ylabel("nDCG@5 (%)")

    fig.suptitle("Fig 4: Compression & Speed Trade-offs (Exact MaxSim vs. BQ vs. MUVERA FDE)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_error_taxonomy(
    error_counts: dict[str, dict[str, int]],
    out_path: Path,
) -> Path:
    """Fig 5: Stacked failure breakdown by error category per pipeline."""
    _style()
    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=200)
    if not error_counts:
        ax.text(0.5, 0.5, "No error taxonomy data", ha="center", va="center")
        fig.savefig(str(out_path), dpi=200)
        plt.close(fig)
        return out_path

    pipelines = list(error_counts.keys())
    categories = [
        ("retrieval_miss", "#ef4444"),
        ("ocr_visual_misread", "#f97316"),
        ("math_reasoning", "#eab308"),
        ("hallucination", "#a855f7"),
        ("incomplete", "#3b82f6"),
    ]
    x = np.arange(len(pipelines))
    bottom = np.zeros(len(pipelines))

    for cat, color in categories:
        vals = np.array([error_counts[p].get(cat, 0) for p in pipelines], dtype=np.float64)
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, label=cat, color=color, width=0.6)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(pipelines, fontsize=8.5, rotation=15, ha="right")
    ax.set_ylabel("Failure Count")
    ax.set_title("Fig 5: Auditable Error Taxonomy Across Pipelines", fontweight="bold")
    ax.legend(fontsize=8, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    return out_path


def plot_fig6_cost_breakeven(
    economics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 6: Amortized total GPU cost per document vs. queries-per-document (N)."""
    _style()
    fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=200)
    curve = economics.get("curve", [])
    if not curve:
        ax.text(0.5, 0.5, "No economics data", ha="center", va="center")
        fig.savefig(str(out_path), dpi=200)
        plt.close(fig)
        return out_path

    ns = [r["queries_per_doc"] for r in curve]
    p3 = [r["p3_total_gpu_s"] for r in curve]
    p4 = [r["p4_total_gpu_s"] for r in curve]

    ax.plot(ns, p3, marker="o", linewidth=2.2, color="#f97316", label="P3: VLM-Parse-at-Ingest + Text RAG")
    ax.plot(ns, p4, marker="s", linewidth=2.2, color="#2563eb", label="P4: Visual RAG (ColPali + Images/Query)")
    ax.set_xscale("log")
    ax.set_xlabel("Queries per Document (N, log scale)")
    ax.set_ylabel("Total Compute per Document (GPU-seconds)")
    ax.set_title("Fig 6: Compute Break-Even Curve (Ingest-Once Parsing vs. Image-Per-Query)", fontweight="bold")

    be = economics.get("breakeven_queries_per_doc")
    if be is not None and be > 0:
        ax.axvline(be, color="#16a34a", linestyle="--", linewidth=1.6, label=f"Break-even: N ≈ {be:.1f} queries/doc")

    ax.legend(fontsize=8.8)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    return out_path


def generate_all_figures(results: dict[str, Any], figures_dir: str | Path) -> list[str]:
    """Generate Figures 1–6 into figures_dir and return list of created PNG paths."""
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    audit = results.get("morphik_repo_audit", {})
    claims = audit.get("blog_claims", {})

    created = [
        plot_fig1_morphik_audit(results.get("tier1", {}), claims, fdir / "fig1_morphik_audit_comparison.png"),
        plot_fig2_slice_heatmap(results.get("tier2b", {}), fdir / "fig2_slice_heatmap.png"),
        plot_fig3_multipage_scaling(results.get("multipage_scaling", {}), fdir / "fig3_multipage_scaling.png"),
        plot_fig4_muvera_pareto(results.get("muvera_ablation", []), fdir / "fig4_muvera_pareto.png"),
        plot_fig5_error_taxonomy(results.get("error_taxonomy", {}), fdir / "fig5_error_taxonomy.png"),
        plot_fig6_cost_breakeven(results.get("economics", {}), fdir / "fig6_cost_breakeven.png"),
    ]
    return [str(p) for p in created]
