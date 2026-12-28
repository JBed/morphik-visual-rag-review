"""Unified Qwen2.5-VL generator (text / images / hybrid) + deterministic CPU mock."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class GenerationResult:
    """Single generation output with exact token breakdown and latency."""

    answer: str
    prompt_tokens: int
    visual_tokens: int
    text_tokens: int
    output_tokens: int
    latency_s: float
    model_id: str


SYSTEM_PROMPT = (
    "You are a precise document QA analyst. Answer the question using ONLY the provided context "
    "(text and/or page images). Preserve exact identifiers (distinguish 0 vs O and 1 vs l vs I), "
    "perform arithmetic step by step when required, and clearly state the final answer. "
    "If the provided context does not contain enough information, say 'INSUFFICIENT_CONTEXT'."
)


class QwenVLGenerator:
    """Unified open-weights Qwen2.5-VL generator supporting text, image, and hybrid modes."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        max_pixels: int = 1024 * 28 * 28,
        min_pixels: int = 256 * 28 * 28,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        # Image patch token ID used by Qwen2.5-VL to count exact vision tokens
        self.image_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def generate(
        self,
        question: str,
        texts: list[str],
        image_paths: list[str],
        mode: str = "hybrid",
        max_new_tokens: int = 512,
    ) -> GenerationResult:
        import torch
        from PIL import Image

        content: list[dict[str, Any]] = []
        opened_images: list[Image.Image] = []

        if mode in ("images", "hybrid") and image_paths:
            for idx, path in enumerate(image_paths):
                img = Image.open(path).convert("RGB")
                opened_images.append(img)
                content.append({"type": "text", "text": f"[Page Image {idx + 1}]"})
                content.append({"type": "image", "image": img})

        if mode in ("text", "hybrid") and texts:
            joined = "\n\n---\n\n".join(
                f"[Page Text {i + 1}]\n{t}" for i, t in enumerate(texts) if t.strip()
            )
            if joined:
                content.append({"type": "text", "text": f"Context:\n{joined}"})

        content.append({"type": "text", "text": f"Question: {question}\n\nAnswer:"})

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt],
            images=opened_images if opened_images else None,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)

        input_ids = inputs["input_ids"][0]
        prompt_tokens = int(input_ids.shape[0])
        if self.image_pad_id is not None and self.image_pad_id >= 0:
            visual_tokens = int((input_ids == self.image_pad_id).sum().item())
        else:
            visual_tokens = 0
        text_tokens = max(prompt_tokens - visual_tokens, 0)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        latency_s = time.perf_counter() - t0

        gen_ids = out_ids[0, prompt_tokens:]
        output_tokens = int(gen_ids.shape[0])
        answer = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        for img in opened_images:
            img.close()

        return GenerationResult(
            answer=answer,
            prompt_tokens=prompt_tokens,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            output_tokens=output_tokens,
            latency_s=latency_s,
            model_id=self.model_id,
        )


class MockDeterministicGenerator:
    """Fast CPU mock generator for unit tests and local dry runs.

    Extracts verbatim numbers/IDs from retrieved text and estimates realistic
    text vs. vision token counts (~1,280 visual tokens per page at 150 DPI).
    """

    def __init__(self, model_id: str = "mock-cpu-generator") -> None:
        self.model_id = model_id

    def generate(
        self,
        question: str,
        texts: list[str],
        image_paths: list[str],
        mode: str = "text",
        max_new_tokens: int = 512,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        joined = "\n".join(texts) if mode in ("text", "hybrid") else ""
        text_tokens = sum(max(1, len(t) // 4) for t in texts) if mode in ("text", "hybrid") else 0
        visual_tokens = len(image_paths) * 1280 if mode in ("images", "hybrid") else 0
        prompt_tokens = text_tokens + visual_tokens + max(1, len(question) // 4)

        if mode == "images" and not joined:
            answer = "INSUFFICIENT_CONTEXT (mock generator cannot read pixels)"
        elif "CTR-2025-" in question:
            matches = re.findall(r"(CTR-2025-\d{2}).*?\$([0-9,]+)", joined, flags=re.S)
            kept = [(cid, int(amt.replace(",", ""))) for cid, amt in matches if int(amt.replace(",", "")) > 10000]
            ids_str = ", ".join(sorted({c for c, _ in kept}))
            total = sum(a for _, a in {c: a for c, a in kept}.items())
            answer = f"IDs: {ids_str} | Sum: ${total:,}" if kept else "INSUFFICIENT_CONTEXT"
        else:
            # Extract closest sentence containing a matching token
            q_terms = set(re.findall(r"[A-Za-z0-9_-]{3,}", question))
            best_line = ""
            best_overlap = 0
            for line in joined.splitlines():
                ls = line.strip()
                if not ls:
                    continue
                overlap = sum(1 for t in q_terms if t in ls)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_line = ls
            answer = best_line if best_line else "INSUFFICIENT_CONTEXT"

        elapsed = time.perf_counter() - t0
        return GenerationResult(
            answer=answer,
            prompt_tokens=prompt_tokens,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            output_tokens=max(1, len(answer) // 4),
            latency_s=elapsed,
            model_id=self.model_id,
        )
