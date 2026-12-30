<div align="center">

# ZeroBrick

**Ultra-low-latency SLM router for dual-system computer-use GUI agents.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-devsatabda%2Fzerobrick--router--qwen3--0.6b-yellow)](https://huggingface.co/devsatabda/zerobrick-router-qwen3-0.6b)
[![Train in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb)
[![Host & Test in Colab](https://img.shields.io/badge/Colab-Host_%26_Test-orange?logo=googlecolab)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_host_and_test.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

</div>

---

**ZeroBrick** is an open-source, QLoRA fine-tuned **Qwen3-0.6B** router (`enable_thinking=False`) built to dispatch computer-use GUI steps between a fast vision clicker and a slower reasoning planner in **~43 ms** on a T4 GPU, returning `{tool_name, confidence}` from calibrated first-token logprobs.

- **Pretrained Model (Hugging Face):** https://huggingface.co/devsatabda/zerobrick-router-qwen3-0.6b
- **Base Model:** `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` (`Qwen/Qwen3-0.6B` in `fp16` for serving)
- **License:** [Apache License 2.0](LICENSE)

---

## Architecture

ZeroBrick separates **intent & execution-state routing** from visual perception:

```mermaid
flowchart LR
    U["User Instruction<br/>+ Optional active_app & prev_status"] --> R["ZeroBrick Router<br/>(Qwen3-0.6B · ~43 ms)"]
    R -->|"fast_vision<br/>(visible click, type, scroll, hotkey)"| FV["System 1: Fast Vision Clicker<br/>(Low-latency Qwen-VLM + Click Bot)"]
    R -->|"reasoning_planner<br/>(multi-step, hidden UI, or prev_status failure)"| RP["System 2: Reasoning Planner<br/>(Plans steps & guides click bot)"]
    FV -->|"prev_status: not_visible / no_screen_change"| R
```

| Route (`tool_name`) | Target System | Routed Scenarios |
| :--- | :--- | :--- |
| **`fast_vision`** | Low-latency Qwen-VLM clicker + click scripts | Single-step visible GUI actions: clicking buttons/icons/tabs, typing into inputs, scrolling, hotkeys. |
| **`reasoning_planner`** | Reasoning & planning model | Multi-step workflows, conditional tasks, buried/nested settings, cross-document form filling, or immediate escalation when `prev_status` reports `not_visible`, `no_screen_change`, `click_missed`, or `element_obscured`. |

---

## Verified Benchmarks (v2)

| Evaluation | Score / Metric | Notes |
| :--- | :--- | :--- |
| **Held-out Test Split (`data/test.jsonl`)** | **147 / 147 (100.00%)** | Group-disjoint & prompt-disjoint across 7 categories |
| **Unseen Real-World OOD Stress Suite** | **14 / 15 (93.3%)** | Casual lowercase prompts, form-from-PDF, `prev_status` escalations |
| **Inference Latency (Colab Tesla T4)** | **43.4 ms median / 88.0 ms max** | Single forward pass (`fp16` merged LoRA, `enable_thinking=False`) |

### Why Logprob Confidence Instead of Text Generation?
Rather than asking an SLM to verbalize a probability (which is poorly calibrated), ZeroBrick runs **one forward pass** and computes softmax probabilities directly over the first-token logits of `fast_vision` and `reasoning_planner` (with optional Temperature Scaling and threshold fallback to `reasoning_planner`).

---

## Google Colab Notebooks (Tesla T4 GPU)

| Notebook | Purpose | Launch |
| :--- | :--- | :--- |
| **Train & Eval (`zerobrick_router_qlora_unsloth.ipynb`)** | Fine-tune `Qwen3-0.6B` with Unsloth 4-bit QLoRA, evaluate on `test.jsonl`, export LoRA / GGUF | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb) |
| **Host & Real-World Test (`zerobrick_router_host_and_test.ipynb`)** | Load [`devsatabda/zerobrick-router-qwen3-0.6b`](https://huggingface.co/devsatabda/zerobrick-router-qwen3-0.6b), run OOD stress tests, expose `POST /route` via Cloudflare Tunnel | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_host_and_test.ipynb) |

---

## Quick Start

### 1. HTTP API (`POST /route`)
When running `zerobrick_router_host_and_test.ipynb`:

```bash
curl -X POST https://<your-tunnel>.trycloudflare.com/route \
  -H "Content-Type: application/json" \
  -d '{"instruction": "Click Save", "active_app": "Chrome", "prev_status": "not_visible"}'
```

Response:
```json
{
  "tool_name": "reasoning_planner",
  "confidence": 1.0,
  "probabilities": {
    "fast_vision": 0.0,
    "reasoning_planner": 1.0
  },
  "latency_ms": 43.4
}
```

### 2. Local Python Wrapper
```bash
pip install -e ".[inference]"
```

```python
from zerobrick import ZeroBrickRouter

router = ZeroBrickRouter("path/to/merged-or-local-model", confidence_threshold=0.70)
decision = router.route("Click the Save button", active_app="Chrome", prev_status="none")
print(decision.tool_name, decision.confidence)
```

---

## Dataset (`data/`)

Generated reproducibly by [`scripts/generate_dataset.py`](scripts/generate_dataset.py) with a 50/50 mix of pure instructions and state-aware prompts (`active_app`, `prev_status`):

| Split | Rows | `fast_vision` | `reasoning_planner` |
| :--- | ---: | ---: | ---: |
| [`data/train.jsonl`](data/train.jsonl) | 1,208 | 610 | 598 |
| [`data/val.jsonl`](data/val.jsonl) | 145 | 71 | 74 |
| [`data/test.jsonl`](data/test.jsonl) | 147 | 72 | 75 |

Categories: `atomic_visible`, `atomic_type`, `atomic_action`, `multi_step`, `hidden_nested`, `failure_escalation`, and `boundary`.

---

## Repository Structure

```text
ZeroBrick/
├── LICENSE                                  # Apache License 2.0
├── pyproject.toml                           # Package metadata & keywords
├── README.md
├── data/
│   ├── train.jsonl                          # Training split (ChatML)
│   ├── val.jsonl                            # Validation split (ChatML)
│   └── test.jsonl                           # Held-out test split (ChatML)
├── notebooks/
│   ├── zerobrick_router_qlora_unsloth.ipynb # Train & eval (Unsloth QLoRA on T4)
│   └── zerobrick_router_host_and_test.ipynb # Host HF model & run real-world tests
├── scripts/
│   └── generate_dataset.py                  # Stratified, leak-free dataset generator
├── zerobrick/
│   ├── __init__.py
│   └── router_inference.py                  # Calibrated {tool_name, confidence} inference
└── tests/
    └── test_dataset_and_notebook.py         # Dataset & notebook validation suite
```

## Development & Tests

```bash
python scripts/generate_dataset.py
python -m unittest discover -s tests -v
```

## License

Released under the [Apache License 2.0](LICENSE).
