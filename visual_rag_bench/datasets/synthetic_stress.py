"""Tier 2b: Deterministic 5-slice synthetic diagnostic PDF stress suite.

Runs 100% on CPU using ReportLab + Matplotlib (Agg backend) to produce real PDFs
with exact ground-truth QA pairs targeting the core claims of Visual RAG vs. Parsing:
  1. visual_charts_slides   - Multi-column KPI cards + rasterized bar/line charts
  2. lookalike_ids_skus     - 0/O and 1/l/I glyph-confusable serial IDs & SKUs
  3. dense_tables_footnotes - Compact 10-col x 28-row 7pt tables with tiny footnote overrides
  4. multipage_scaling_split - 20-page ledger with split table header + scattered amendments
  5. exhaustive_filter_trap - 12 separate 2-page vendor contracts ("all contracts > $10K")
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from visual_rag_bench.datasets.schema import CorpusBundle, DocumentPage, EvalQuery, render_pdf_to_pages


def _make_bar_chart_png(
    title: str,
    labels: list[str],
    series_a: list[float],
    series_b: list[float],
    name_a: str,
    name_b: str,
) -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=160)
    x = list(range(len(labels)))
    width = 0.36
    bars_a = ax.bar([i - width / 2 for i in x], series_a, width, label=name_a, color="#2563eb")
    bars_b = ax.bar([i + width / 2 for i in x], series_b, width, label=name_b, color="#f97316")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("USD Millions", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in list(bars_a) + list(bars_b):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(series_a + series_b) * 0.02,
            f"${h:.1f}M",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def _build_slice1_visual_charts(pdf_dir: Path, rng: random.Random, compact: bool) -> tuple[str, str, list[EvalQuery]]:
    """Multi-column KPI slide + rasterized charts whose values are NOT in PDF text layer."""
    doc_id = "slice1_visual_charts"
    pdf_path = pdf_dir / f"{doc_id}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    w, h = landscape(letter)
    queries: list[EvalQuery] = []

    n_slides = 3 if compact else 5
    companies = ["ApexGrid", "NovaCore", "HelioLabs", "VertexIO", "QuantaSys"]
    quarters = ["Q1", "Q2", "Q3", "Q4"]

    for s_idx in range(n_slides):
        comp = companies[s_idx]
        # Top title
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 18)
        c.drawString(40, h - 46, f"{comp} FY2025 Investor Metrics")

        # 3-column KPI cards (designed so raw reading-order text mixes labels/numbers)
        yoy = rng.randint(24, 98)
        arr = round(rng.uniform(120, 840), 1)
        nrr = rng.randint(108, 138)
        cards = [
            (f"+{yoy}% Y/Y", "Commercial Revenue Growth"),
            (f"${arr:.1f}M", "Annual Recurring Revenue"),
            (f"{nrr}%", "Net Dollar Retention"),
        ]
        card_w = 210
        for j, (big_val, label) in enumerate(cards):
            x0 = 40 + j * (card_w + 25)
            c.setFillColor(colors.HexColor("#f1f5f9"))
            c.roundRect(x0, h - 140, card_w, 72, 8, fill=1, stroke=0)
            c.setFillColor(colors.HexColor("#1d4ed8"))
            c.setFont("Helvetica-Bold", 24)
            c.drawString(x0 + 16, h - 102, big_val)
            c.setFillColor(colors.HexColor("#334155"))
            c.setFont("Helvetica", 10)
            c.drawString(x0 + 16, h - 124, label)

        # Rasterized bar chart (values live ONLY inside pixels, absent from native PDF text)
        rev_a = [round(rng.uniform(18, 65), 1) for _ in quarters]
        rev_b = [round(rng.uniform(12, 48), 1) for _ in quarters]
        png_bytes = _make_bar_chart_png(
            f"{comp} Quarterly Segment Revenue (Chart Only)",
            quarters,
            rev_a,
            rev_b,
            "Enterprise",
            "Self-Serve",
        )
        c.drawImage(ImageReader(io.BytesIO(png_bytes)), 60, 48, width=w - 120, height=345)
        c.showPage()

        target_q_idx = s_idx % len(quarters)
        target_q = quarters[target_q_idx]
        queries.append(
            EvalQuery(
                query_id=f"s1_chart_{s_idx:02d}",
                question=f"From the chart in {comp}'s FY2025 Investor Metrics slide, what was Enterprise revenue in {target_q} (in USD millions)?",
                answer=f"{rev_a[target_q_idx]:.1f}",
                relevant_pages=[(doc_id, s_idx)],
                slice_name="visual_charts_slides",
                scorer_type="numeric",
                metadata={"company": comp, "quarter": target_q, "chart_only": True},
            )
        )
        queries.append(
            EvalQuery(
                query_id=f"s1_diff_{s_idx:02d}",
                question=f"On {comp}'s FY2025 slide chart, by how many USD millions did Enterprise exceed Self-Serve revenue in Q4?",
                answer=f"{rev_a[3] - rev_b[3]:.1f}",
                relevant_pages=[(doc_id, s_idx)],
                slice_name="visual_charts_slides",
                scorer_type="numeric",
                metadata={"company": comp, "quarter": "Q4", "chart_only": True},
            )
        )

    c.save()
    return doc_id, str(pdf_path), queries


def _build_slice2_lookalike_ids(pdf_dir: Path, rng: random.Random, compact: bool) -> tuple[str, str, list[EvalQuery]]:
    """Hardware catalog with 0/O and 1/l/I confusable SKUs/serials embedded in native text."""
    doc_id = "slice2_lookalike_ids"
    pdf_path = pdf_dir / f"{doc_id}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    w, h = letter
    queries: list[EvalQuery] = []

    families = [
        ("SKU-0O1lI-842", "SKU-O01Il-842", "SKU-0011I-842"),
        ("INV-2025-O0l1", "INV-2025-0Ol1", "INV-2025-001I"),
        ("SER-l1I0O-9A7", "SER-1lI0O-9A7", "SER-I1lO0-9A7"),
        ("LOT-O10lI-44X", "LOT-0l01I-44X", "LOT-01Ol1-44X"),
    ]
    n_pages = 2 if compact else 4
    rows_per_page = 12

    all_entries: list[tuple[str, float, str, int]] = []
    for p_idx in range(n_pages):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(48, h - 48, f"Precision Parts Catalog — Page {p_idx + 1}")
        c.setFont("Helvetica", 9)
        c.drawString(48, h - 66, "Verify exact SKU/Serial characters (digits 0/1 vs. letters O/l/I) before ordering.")

        y = h - 102
        c.setFont("Helvetica-Bold", 9)
        c.drawString(48, y, "Identifier")
        c.drawString(210, y, "Unit Price (USD)")
        c.drawString(330, y, "Lead Time")
        c.drawString(420, y, "Warehouse Code")
        y -= 18

        fam = families[p_idx % len(families)]
        c.setFont("Helvetica", 9)
        for r_idx in range(rows_per_page):
            if r_idx < len(fam):
                sku = fam[r_idx]
            else:
                token = "".join(rng.choice("0O1lI") for _ in range(5))
                sku = f"PRT-{token}-{rng.randint(100, 999)}"
            price = round(rng.uniform(115.0, 4890.0), 2)
            lead = f"{rng.randint(2, 18)} days"
            wh = f"WH-{''.join(rng.choice('0O1lI') for _ in range(3))}"
            c.drawString(48, y, sku)
            c.drawString(210, y, f"${price:,.2f}")
            c.drawString(330, y, lead)
            c.drawString(420, y, wh)
            all_entries.append((sku, price, wh, p_idx))
            y -= 24
        c.showPage()

    c.save()

    # Query exact price by confusable SKU + reverse lookup of exact SKU by warehouse code
    for i in range(min(4 if compact else 8, len(all_entries))):
        sku, price, wh, p_idx = all_entries[i * 3 if (i * 3) < len(all_entries) else i]
        if i % 2 == 0:
            queries.append(
                EvalQuery(
                    query_id=f"s2_price_{i:02d}",
                    question=f"What is the exact unit price in USD for identifier {sku}? Note: distinguish 0 vs O and 1 vs l vs I exactly.",
                    answer=f"{price:.2f}",
                    relevant_pages=[(doc_id, p_idx)],
                    slice_name="lookalike_ids_skus",
                    scorer_type="numeric",
                    metadata={"sku": sku},
                )
            )
        else:
            queries.append(
                EvalQuery(
                    query_id=f"s2_exactid_{i:02d}",
                    question=f"Which exact identifier has unit price ${price:,.2f} and warehouse code {wh}? Return the exact identifier verbatim.",
                    answer=sku,
                    relevant_pages=[(doc_id, p_idx)],
                    slice_name="lookalike_ids_skus",
                    scorer_type="exact_id",
                    metadata={"sku": sku},
                )
            )
    return doc_id, str(pdf_path), queries


def _build_slice3_dense_tables(pdf_dir: Path, rng: random.Random, compact: bool) -> tuple[str, str, list[EvalQuery]]:
    """Compact 10-column x 28-row 6.5pt financial table with tiny footnote overrides."""
    doc_id = "slice3_dense_tables"
    pdf_path = pdf_dir / f"{doc_id}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    w, h = landscape(letter)
    queries: list[EvalQuery] = []

    n_pages = 2 if compact else 3
    cols = ["Line Item", "FY22", "FY23", "Q1'24", "Q2'24", "Q3'24", "Q4'24", "Q1'25", "Q2'25", "YoY %"]
    col_x = [30, 180, 240, 300, 360, 420, 480, 540, 600, 665]

    for p_idx in range(n_pages):
        c.setFont("Helvetica-Bold", 11)
        c.drawString(30, h - 34, f"Consolidated Schedule {p_idx + 1}: Operating Segment Detail ($ in millions)")
        y = h - 54
        c.setFont("Helvetica-Bold", 7)
        for cx, col_name in zip(col_x, cols):
            c.drawString(cx, y, col_name)
        c.line(28, y - 3, 735, y - 3)
        y -= 14

        fn_row = 7 + p_idx * 3
        fn_adj = round(rng.uniform(4.2, 22.8), 1)
        raw_target_val = 0.0
        target_item_name = ""

        c.setFont("Helvetica", 6.5)
        for r_idx in range(28):
            item_name = f"Segment_{p_idx + 1}_Metric_{r_idx:02d}"
            vals = [round(rng.uniform(10.0, 999.9), 1) for _ in range(8)]
            yoy = round(100.0 * (vals[7] - vals[5]) / max(vals[5], 1.0), 1)
            label = f"{item_name} (1)" if r_idx == fn_row else item_name
            c.drawString(col_x[0], y, label)
            for ci, v in enumerate(vals):
                c.drawString(col_x[ci + 1], y, f"{v:.1f}")
            c.drawString(col_x[9], y, f"{yoy:+.1f}%")
            if r_idx == fn_row:
                raw_target_val = vals[6]  # Q1'25
                target_item_name = item_name
            y -= 15.5

        c.line(28, y + 6, 735, y + 6)
        c.setFont("Helvetica", 6)
        c.drawString(
            30,
            y - 6,
            f"(1) Q1'25 reported figure excludes a ${fn_adj:.1f}M one-time restructuring adjustment; adjusted Q1'25 = reported + {fn_adj:.1f}M.",
        )
        c.showPage()

        queries.append(
            EvalQuery(
                query_id=f"s3_cell_{p_idx:02d}",
                question=f"In Consolidated Schedule {p_idx + 1}, what is the reported Q1'25 value for {target_item_name}?",
                answer=f"{raw_target_val:.1f}",
                relevant_pages=[(doc_id, p_idx)],
                slice_name="dense_tables_footnotes",
                scorer_type="numeric",
            )
        )
        queries.append(
            EvalQuery(
                query_id=f"s3_fn_adj_{p_idx:02d}",
                question=f"In Consolidated Schedule {p_idx + 1}, applying footnote (1), what is the adjusted Q1'25 value for {target_item_name}?",
                answer=f"{raw_target_val + fn_adj:.1f}",
                relevant_pages=[(doc_id, p_idx)],
                slice_name="dense_tables_footnotes",
                scorer_type="numeric",
            )
        )

    c.save()
    return doc_id, str(pdf_path), queries


def _build_slice4_multipage_scaling(pdf_dir: Path, rng: random.Random, compact: bool) -> tuple[str, str, list[EvalQuery]]:
    """20-page (or 12-page compact) contract ledger with split table header and scattered clauses."""
    doc_id = "slice4_multipage_ledger"
    pdf_path = pdf_dir / f"{doc_id}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    w, h = letter

    n_pages = 12 if compact else 20
    amendment_pages = [1, 5, 9] if compact else [1, 5, 10, 15, 18]
    amendment_caps: dict[int, int] = {}

    for p_idx in range(n_pages):
        c.setFont("Helvetica-Bold", 12)
        c.drawString(48, h - 46, f"Master Services Ledger — Page {p_idx + 1} of {n_pages}")
        y = h - 78

        # Split table across pages 0..2: header appears ONLY on page 0
        if p_idx == 0:
            c.setFont("Helvetica-Bold", 9)
            c.drawString(48, y, "Line # | Region | Quarter | Allocation (USD) | Status")
            c.line(48, y - 4, 540, y - 4)
            y -= 20
        if p_idx < 3:
            c.setFont("Helvetica", 9)
            for row in range(18):
                alloc = rng.randint(50, 950) * 100
                line_no = p_idx * 18 + row + 1
                c.drawString(48, y, f"L-{line_no:03d} | NA-{row % 4 + 1} | Q{row % 4 + 1} | ${alloc:,} | Active")
                y -= 22

        if p_idx in amendment_pages:
            cap = rng.randint(15, 95) * 1000
            amendment_caps[p_idx] = cap
            c.setFont("Helvetica-Bold", 10)
            c.drawString(48, y - 16, f"Amendment Clause A-{p_idx + 1:02d}: Revised Liability Cap")
            c.setFont("Helvetica", 9.5)
            c.drawString(
                48,
                y - 34,
                f"Effective immediately, Section {p_idx + 1}.4 updates the cumulative rebate cap to ${cap:,} USD.",
            )
            y -= 60

        # Filler paragraphs to simulate realistic enterprise PDF density
        c.setFont("Helvetica", 9)
        for para in range(6):
            if y < 90:
                break
            c.drawString(
                48,
                y,
                f"Standard provision {p_idx + 1}.{para + 1}: Party shall maintain compliance records for 7 fiscal years.",
            )
            y -= 28

        c.showPage()
    c.save()

    total_cap = sum(amendment_caps.values())
    queries = [
        EvalQuery(
            query_id="s4_multi_cap_sum",
            question=(
                f"Across all Amendment Clause revised liability caps in the {n_pages}-page Master Services Ledger, "
                "what is the total sum in USD?"
            ),
            answer=str(total_cap),
            relevant_pages=[(doc_id, p) for p in amendment_pages],
            slice_name="multipage_scaling_split",
            scorer_type="numeric",
            metadata={"amendment_pages": amendment_pages, "caps": amendment_caps},
        ),
        EvalQuery(
            query_id="s4_last_amendment",
            question=(
                f"What is the revised liability cap in USD specified by Amendment Clause A-{amendment_pages[-1] + 1:02d}?"
            ),
            answer=str(amendment_caps[amendment_pages[-1]]),
            relevant_pages=[(doc_id, amendment_pages[-1])],
            slice_name="multipage_scaling_split",
            scorer_type="numeric",
        ),
    ]
    return doc_id, str(pdf_path), queries


def _build_slice5_exhaustive_filter(
    pdf_dir: Path,
    rng: random.Random,
    compact: bool,
) -> tuple[list[tuple[str, str]], list[EvalQuery]]:
    """12 separate 2-page vendor contracts (7 above $10K, 5 below) — Morphik's exact pitch."""
    n_contracts = 8 if compact else 12
    n_above = 5 if compact else 7
    penalties: list[tuple[str, int, bool]] = []
    for i in range(n_contracts):
        cid = f"CTR-{2025}-{i + 1:02d}"
        if i < n_above:
            pen = rng.randint(12, 48) * 1000
            penalties.append((cid, pen, True))
        else:
            pen = rng.randint(2, 9) * 1000
            penalties.append((cid, pen, False))
    rng.shuffle(penalties)

    doc_paths: list[tuple[str, str]] = []
    above_ids: list[str] = []
    above_sum = 0
    above_pages: list[tuple[str, int]] = []

    for cid, pen, is_above in penalties:
        doc_id = f"slice5_{cid}"
        pdf_path = pdf_dir / f"{doc_id}.pdf"
        c = canvas.Canvas(str(pdf_path), pagesize=letter)
        w, h = letter

        # Page 0: Cover & boilerplate
        c.setFont("Helvetica-Bold", 14)
        c.drawString(48, h - 54, f"Vendor Supply Agreement — {cid}")
        c.setFont("Helvetica", 10)
        c.drawString(48, h - 90, "1. Scope of Services: Standard hardware maintenance and cloud telemetry support.")
        c.drawString(48, h - 115, "2. Term: 24 months from the effective date unless renewed in writing.")
        c.showPage()

        # Page 1: Penalty clause
        c.setFont("Helvetica-Bold", 12)
        c.drawString(48, h - 54, f"{cid} — Section 8: Service Level Penalties")
        c.setFont("Helvetica", 10)
        c.drawString(
            48,
            h - 90,
            f"In the event of an unscheduled outage exceeding 4 hours, Vendor shall owe a penalty of ${pen:,}.",
        )
        c.showPage()
        c.save()

        doc_paths.append((doc_id, str(pdf_path)))
        if is_above:
            above_ids.append(cid)
            above_sum += pen
            above_pages.append((doc_id, 1))

    above_ids.sort()
    queries = [
        EvalQuery(
            query_id="s5_all_above_10k",
            question=(
                "List ALL contract IDs (format CTR-2025-XX) with penalty clauses strictly over $10,000, "
                "and report their total combined penalty sum in USD."
            ),
            answer=f"IDs: {', '.join(above_ids)} | Sum: ${above_sum:,}",
            relevant_pages=above_pages,
            slice_name="exhaustive_filter_trap",
            scorer_type="exhaustive_set",
            metadata={"gold_ids": above_ids, "gold_sum": above_sum},
        )
    ]
    return doc_paths, queries


def generate_synthetic_stress_suite(
    out_dir: str | Path = "data/synthetic_stress",
    seed: int = 42,
    dpi: int = 150,
    compact: bool = False,
) -> CorpusBundle:
    """Generate the 5-slice deterministic synthetic PDF stress suite and render pages."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    pdf_dir = out_dir / "pdfs"
    rendered_dir = out_dir / f"rendered_{dpi}dpi"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir.mkdir(parents=True, exist_ok=True)

    doc_specs: list[tuple[str, str]] = []
    queries: list[EvalQuery] = []

    d1, p1, q1 = _build_slice1_visual_charts(pdf_dir, rng, compact)
    doc_specs.append((d1, p1))
    queries.extend(q1)

    d2, p2, q2 = _build_slice2_lookalike_ids(pdf_dir, rng, compact)
    doc_specs.append((d2, p2))
    queries.extend(q2)

    d3, p3, q3 = _build_slice3_dense_tables(pdf_dir, rng, compact)
    doc_specs.append((d3, p3))
    queries.extend(q3)

    d4, p4, q4 = _build_slice4_multipage_scaling(pdf_dir, rng, compact)
    doc_specs.append((d4, p4))
    queries.extend(q4)

    d5_specs, q5 = _build_slice5_exhaustive_filter(pdf_dir, rng, compact)
    doc_specs.extend(d5_specs)
    queries.extend(q5)

    pages: list[DocumentPage] = []
    pdf_paths: dict[str, str] = {}
    for doc_id, pdf_path in doc_specs:
        pdf_paths[doc_id] = pdf_path
        pages.extend(render_pdf_to_pages(pdf_path, doc_id, rendered_dir, dpi=dpi))

    return CorpusBundle(
        name="tier2b_synthetic_stress",
        pages=pages,
        queries=queries,
        pdf_paths=pdf_paths,
        metadata={"seed": seed, "dpi": dpi, "compact": compact},
    )
