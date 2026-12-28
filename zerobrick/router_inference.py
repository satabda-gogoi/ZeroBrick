"""Calibrated single-forward-pass inference helper for the ZeroBrick Router SLM.

Computes ``{tool_name, confidence}`` directly from candidate route first-token
logits with optional Temperature Scaling calibration rather than relying on
verbalized LLM confidence text.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_ROUTE_LABELS: tuple[str, ...] = ("fast_vision", "reasoning_planner")

SYSTEM_PROMPT = (
    "You are ZeroBrick, a low-latency router for a computer-use GUI agent.\n"
    "Output ONLY one route label:\n"
    "- fast_vision: single-step visible GUI action (click visible item, type, scroll, hotkey).\n"
    "- reasoning_planner: multi-step/complex task, hidden/nested UI, or recovery after failure/missing element."
)


@dataclass(frozen=True)
class RouteDecision:
    """Structured output matching ZeroBrick's ``{tool_name, confidence}`` contract."""

    tool_name: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    escalated_by_threshold: bool = False


def softmax_with_temperature(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not logits:
        raise ValueError("logits must not be empty")
    scaled = [float(x) / temperature for x in logits]
    max_val = max(scaled)
    exps = [math.exp(v - max_val) for v in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def format_router_user_prompt(
    instruction: str,
    *,
    active_app: str | None = None,
    prev_status: str = "none",
    visible_ui_hints: Sequence[str] | str = "unknown",
) -> str:
    """Format instruction + optional lightweight GUI state into the trained prompt layout."""
    has_state = bool(active_app) or prev_status != "none" or visible_ui_hints != "unknown"
    if not has_state:
        return instruction.strip()

    if isinstance(visible_ui_hints, str):
        hints_str = visible_ui_hints
    else:
        hints_str = ", ".join(visible_ui_hints) if visible_ui_hints else "unknown"

    return (
        f"instruction: {instruction.strip()}\n"
        f"active_app: {active_app or 'unknown'}\n"
        f"prev_status: {prev_status}\n"
        f"visible_ui_hints: {hints_str}"
    )


class ZeroBrickRouter:
    """Local Transformers/PEFT wrapper for calibrated ZeroBrick routing."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        route_labels: Sequence[str] = DEFAULT_ROUTE_LABELS,
        temperature: float | None = None,
        confidence_threshold: float = 0.60,
        fallback_route: str = "reasoning_planner",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.route_labels = tuple(route_labels)
        self.confidence_threshold = confidence_threshold
        self.fallback_route = fallback_route

        model_dir = Path(model_path)
        cal_file = model_dir / "calibration.json"
        if temperature is not None:
            self.temperature = float(temperature)
        elif cal_file.exists():
            cfg = json.loads(cal_file.read_text(encoding="utf-8"))
            self.temperature = float(cfg.get("temperature", 1.0))
        else:
            self.temperature = 1.0

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()

        self.candidate_ids = []
        for lbl in self.route_labels:
            ids = self.tokenizer.encode(lbl, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Tokenizer produced empty IDs for label {lbl!r}")
            self.candidate_ids.append(ids[0])

        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("Route labels must map to distinct first token IDs.")

    def _apply_template(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def route(
        self,
        instruction: str,
        *,
        active_app: str | None = None,
        prev_status: str = "none",
        visible_ui_hints: Sequence[str] | str = "unknown",
    ) -> RouteDecision:
        """Predict route label and calibrated confidence in a single forward pass."""
        user_content = format_router_user_prompt(
            instruction,
            active_app=active_app,
            prev_status=prev_status,
            visible_ui_hints=visible_ui_hints,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = self._apply_template(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        t0 = time.perf_counter()
        with self._torch.inference_mode():
            outputs = self.model(**inputs)
            if self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            pair_logits = (
                outputs.logits[0, -1, self.candidate_ids].float().cpu().tolist()
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = softmax_with_temperature(pair_logits, self.temperature)
        prob_map = {lbl: round(p, 4) for lbl, p in zip(self.route_labels, probs)}

        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        best_label = self.route_labels[best_idx]
        best_conf = probs[best_idx]

        escalated = False
        if best_conf < self.confidence_threshold and best_label != self.fallback_route:
            best_label = self.fallback_route
            escalated = True

        return RouteDecision(
            tool_name=best_label,
            confidence=round(best_conf, 4),
            probabilities=prob_map,
            latency_ms=round(latency_ms, 2),
            escalated_by_threshold=escalated,
        )
