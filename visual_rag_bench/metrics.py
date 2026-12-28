"""Retrieval metrics, paired bootstrap CIs, deterministic QA scorers, LLM judge, and cost model."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


def ndcg_at_k(
    retrieved: list[tuple[str, int]],
    relevant: list[tuple[str, int]],
    k: int = 5,
) -> float:
    """Compute binary-relevance nDCG@k."""
    if not relevant:
        return 0.0
    rel_set = set(relevant)
    dcg = 0.0
    for i, key in enumerate(retrieved[:k]):
        if key in rel_set:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(
    retrieved: list[tuple[str, int]],
    relevant: list[tuple[str, int]],
    k: int = 5,
) -> float:
    """Compute Recall@k."""
    if not relevant:
        return 0.0
    rel_set = set(relevant)
    hits = len(rel_set.intersection(retrieved[:k]))
    return hits / len(rel_set)


def mrr(
    retrieved: list[tuple[str, int]],
    relevant: list[tuple[str, int]],
) -> float:
    """Compute Mean Reciprocal Rank for a single query."""
    if not relevant:
        return 0.0
    rel_set = set(relevant)
    for i, key in enumerate(retrieved):
        if key in rel_set:
            return 1.0 / (i + 1)
    return 0.0


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap CI (plus paired diff CI/p-value if scores_b given)."""
    a = np.asarray(scores_a, dtype=np.float64)
    if len(a) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = a[idx].mean(axis=1)
    lo = float(np.quantile(boot_a, alpha / 2))
    hi = float(np.quantile(boot_a, 1 - alpha / 2))
    res: dict[str, float] = {
        "mean": float(a.mean()),
        "ci_low": lo,
        "ci_high": hi,
    }
    if scores_b is not None and len(scores_b) == n:
        b = np.asarray(scores_b, dtype=np.float64)
        diff = a - b
        boot_d = diff[idx].mean(axis=1)
        p_val = float(2.0 * min(np.mean(boot_d <= 0.0), np.mean(boot_d >= 0.0)))
        res["diff_mean"] = float(diff.mean())
        res["diff_ci_low"] = float(np.quantile(boot_d, alpha / 2))
        res["diff_ci_high"] = float(np.quantile(boot_d, 1 - alpha / 2))
        res["p_value"] = min(p_val, 1.0)
    return res


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values (handling commas, $, %, and sign)."""
    if not text:
        return []
    matches = re.findall(r"[-+]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?|[-+]?\$?\d+(?:\.\d+)?%?", text)
    nums: list[float] = []
    for m in matches:
        clean = m.replace(",", "").replace("$", "").replace("%", "")
        try:
            nums.append(float(clean))
        except ValueError:
            continue
    return nums


def score_exact_id(pred: str, gold_id: str) -> dict[str, Any]:
    """Case-sensitive exact identifier match (strict on 0/O and 1/l/I)."""
    gold_clean = gold_id.strip()
    pred_clean = pred or ""
    # Word-boundary-like check allowing punctuation boundaries
    pattern = rf"(?<![A-Za-z0-9]){re.escape(gold_clean)}(?![A-Za-z0-9])"
    hit = bool(re.search(pattern, pred_clean))
    return {
        "verdict": "CORRECT" if hit else "INCORRECT",
        "score": 1.0 if hit else 0.0,
        "error_type": "none" if hit else "ocr_visual_misread",
        "rationale": f"Exact case-sensitive match for '{gold_clean}': {hit}",
    }


def score_numeric(pred: str, gold: str, tol: float = 0.1) -> dict[str, Any]:
    """Check whether any numeric value in pred matches gold within tolerance (default ±0.1)."""
    if not pred or "INSUFFICIENT_CONTEXT" in pred:
        return {
            "verdict": "INCORRECT",
            "score": 0.0,
            "error_type": "retrieval_miss",
            "rationale": "Model reported insufficient context.",
        }
    g_nums = extract_numbers(gold)
    p_nums = extract_numbers(pred)
    if not g_nums:
        hit = gold.strip().lower() in pred.lower()
        return {
            "verdict": "CORRECT" if hit else "INCORRECT",
            "score": 1.0 if hit else 0.0,
            "error_type": "none" if hit else "hallucination",
            "rationale": f"Text fallback match: {hit}",
        }
    target = g_nums[0]
    matched = any(abs(pn - target) <= max(tol, abs(target) * 1e-4) for pn in p_nums)
    return {
        "verdict": "CORRECT" if matched else "INCORRECT",
        "score": 1.0 if matched else 0.0,
        "error_type": "none" if matched else "ocr_visual_misread",
        "rationale": f"Target={target}, extracted={p_nums[:6]}, tol={tol}",
    }


def score_exhaustive_set(
    pred: str,
    gold_ids: list[str],
    gold_sum: float,
    tol: float = 1.0,
) -> dict[str, Any]:
    """Evaluate exhaustive filtering/aggregation query (e.g., all contracts > $10K)."""
    found_ids = set(re.findall(r"CTR-\d{4}-\d{2}", pred or ""))
    gold_set = set(gold_ids)
    tp = len(found_ids & gold_set)
    prec = tp / len(found_ids) if found_ids else 0.0
    rec = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Check total sum match
    p_nums = extract_numbers(pred or "")
    sum_ok = any(abs(pn - gold_sum) <= tol for pn in p_nums)
    exact_ok = (found_ids == gold_set) and sum_ok

    if exact_ok:
        verdict, err = "CORRECT", "none"
    elif f1 >= 0.5:
        verdict, err = "PARTIAL", "incomplete"
    else:
        verdict, err = "INCORRECT", "retrieval_miss"

    return {
        "verdict": verdict,
        "score": 1.0 if exact_ok else round(f1 * 0.5, 4),
        "set_precision": round(prec, 4),
        "set_recall": round(rec, 4),
        "set_f1": round(f1, 4),
        "sum_exact": sum_ok,
        "error_type": err,
        "rationale": f"Found {len(found_ids)}/{len(gold_set)} IDs (F1={f1:.2f}), sum_exact={sum_ok}",
    }


JUDGE_SYSTEM_PROMPT = (
    "You are a strict, auditable evaluation judge comparing a RAG system answer to a ground-truth answer. "
    "Respond ONLY with a valid JSON object containing keys: "
    '"verdict" ("CORRECT", "PARTIAL", or "INCORRECT"), '
    '"error_type" ("none", "retrieval_miss", "ocr_visual_misread", "math_reasoning", "hallucination", or "incomplete"), '
    'and "rationale" (one concise sentence). '
    "Numeric rounding differences <= 0.1 decimal places are acceptable as CORRECT."
)


class StructuredLLMJudge:
    """Auditable open-weights LLM judge returning strict JSON verdicts + error categories."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": "auto" if self.device == "cuda" else None,
        }
        if load_in_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()

    def unload(self) -> None:
        """Free judge model weights and tokenizer from GPU memory."""
        from visual_rag_bench.config import release_gpu_memory

        self.model = None
        self.tokenizer = None
        release_gpu_memory()

    def judge(
        self,
        question: str,
        gold_answer: str,
        system_answer: str,
        max_new_tokens: int = 512,
    ) -> dict[str, Any]:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("StructuredLLMJudge has been unloaded.")

        user_prompt = (
            f"Question: {question}\n\n"
            f"Ground Truth Answer: {gold_answer}\n\n"
            f"System Answer: {system_answer}\n\n"
            "Return JSON only:"
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen = self.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()
        del inputs, out_ids
        return _parse_judge_json(gen)


def _parse_judge_json(raw: str) -> dict[str, Any]:
    """Robustly parse judge JSON without failing on markdown fences or trailing prose."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            verdict = str(obj.get("verdict", "INCORRECT")).upper()
            if verdict not in ("CORRECT", "PARTIAL", "INCORRECT"):
                verdict = "INCORRECT"
            return {
                "verdict": verdict,
                "score": 1.0 if verdict == "CORRECT" else (0.5 if verdict == "PARTIAL" else 0.0),
                "error_type": str(obj.get("error_type", "none" if verdict == "CORRECT" else "hallucination")),
                "rationale": str(obj.get("rationale", "")),
            }
        except json.JSONDecodeError:
            pass
    verdict = "CORRECT" if "CORRECT" in cleaned.upper() and "INCORRECT" not in cleaned.upper() else "INCORRECT"
    return {
        "verdict": verdict,
        "score": 1.0 if verdict == "CORRECT" else 0.0,
        "error_type": "none" if verdict == "CORRECT" else "hallucination",
        "rationale": cleaned[:240],
    }


def score_answer_dispatch(
    query_scorer_type: str,
    pred: str,
    gold: str,
    metadata: dict[str, Any] | None = None,
    llm_judge: Any | None = None,
    question: str = "",
    tol: float = 0.1,
) -> dict[str, Any]:
    """Route an answer to the right deterministic scorer or auditable LLM judge."""
    meta = metadata or {}
    if query_scorer_type == "exact_id":
        return score_exact_id(pred, gold)
    if query_scorer_type == "numeric":
        return score_numeric(pred, gold, tol=tol)
    if query_scorer_type == "exhaustive_set":
        return score_exhaustive_set(
            pred,
            gold_ids=list(meta.get("gold_ids", [])),
            gold_sum=float(meta.get("gold_sum", 0.0)),
        )
    if llm_judge is not None:
        return llm_judge.judge(question=question, gold_answer=gold, system_answer=pred)
    # Offline fallback for CPU dry-run
    return score_numeric(pred, gold, tol=tol)


@dataclass
class BreakevenPoint:
    """Amortized per-document cost comparison point across query counts."""

    queries_per_doc: int
    p3_ingest_gpu_s: float
    p4_visual_gpu_s: float
    p3_usd: float
    p4_usd: float


def compute_breakeven_curve(
    p3_ingest_s_per_doc: float,
    p3_query_s: float,
    p4_ingest_s_per_doc: float,
    p4_query_s: float,
    query_counts: list[int] | None = None,
    gpu_hourly_usd: float = 1.65,
) -> dict[str, Any]:
    """Compute amortized GPU-seconds and USD per document as a function of query reuse N."""
    if query_counts is None:
        query_counts = [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000]
    usd_per_s = gpu_hourly_usd / 3600.0
    points: list[dict[str, float]] = []
    breakeven_n: float | None = None

    delta_q = p4_query_s - p3_query_s
    delta_ing = p3_ingest_s_per_doc - p4_ingest_s_per_doc
    if delta_q > 0 and delta_ing > 0:
        breakeven_n = delta_ing / delta_q

    for n in query_counts:
        p3_tot = p3_ingest_s_per_doc + n * p3_query_s
        p4_tot = p4_ingest_s_per_doc + n * p4_query_s
        points.append(
            {
                "queries_per_doc": int(n),
                "p3_total_gpu_s": round(p3_tot, 4),
                "p4_total_gpu_s": round(p4_tot, 4),
                "p3_usd": round(p3_tot * usd_per_s, 6),
                "p4_usd": round(p4_tot * usd_per_s, 6),
            }
        )

    return {
        "p3_ingest_s_per_doc": round(p3_ingest_s_per_doc, 4),
        "p3_query_s": round(p3_query_s, 4),
        "p4_ingest_s_per_doc": round(p4_ingest_s_per_doc, 4),
        "p4_query_s": round(p4_query_s, 4),
        "gpu_hourly_usd": gpu_hourly_usd,
        "breakeven_queries_per_doc": round(breakeven_n, 2) if breakeven_n is not None else None,
        "curve": points,
    }
