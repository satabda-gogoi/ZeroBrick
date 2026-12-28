# ZeroBrick — Computer-Use Router SLM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb)

**ZeroBrick** is a compact, low-latency **Router SLM** (default: `unsloth/Qwen3-0.6B-unsloth-bnb-4bit`, `enable_thinking=False`) designed for a dual-system **Computer-Use Agent**.

It routes every incoming GUI step between two specialized execution paths:

| Route Label (`tool_name`) | Target Model | When Selected |
| :--- | :--- | :--- |
| **`fast_vision`** | Low-latency fine-tuned Qwen-VLM clicker (`skyhigh`) + click script | Direct, single-step visible GUI actions (clicking obvious buttons/icons, typing into focused fields, scrolling, simple hotkeys). |
| **`reasoning_planner`** | Slow Reasoning / Planning Model | Complex multi-step workflows, conditional tasks, buried/nested settings, or immediate escalation when `prev_status` is `not_visible` / `no_screen_change` or the target is missing from `visible_ui_hints`. |

## Why Logprob Confidence + Optional State Metadata?

1. **No Hallucinated Confidence Text:** The SLM generates only the route label (`fast_vision` or `reasoning_planner`). The `confidence` score (`0.0–1.0`) is computed mathematically from the **softmax over candidate token logprobs**, calibrated with **Temperature Scaling** on the validation split (`data/val.jsonl`).
2. **State-Aware Routing (50/50 Dataset Mix):** Text alone cannot always tell whether a button is currently visible on screen. ZeroBrick trains on both:
   - **Pure instructions** (`state: unknown`), and
   - **Lightweight runner state** (`active_app`, `prev_status`, `visible_ui_hints` from fast CPU OCR/UIAutomation).

## Repository Structure

```text
ZeroBrick/
├── data/
│   ├── train.jsonl          # Training split (ChatML messages)
│   ├── val.jsonl            # Validation & temperature-scaling split
│   └── test.jsonl           # Held-out evaluation split
├── notebooks/
│   └── zerobrick_router_qlora_unsloth.ipynb   # Google Colab T4 QLoRA notebook
├── scripts/
│   └── generate_dataset.py  # Reproducible stratified dataset generator
├── zerobrick/
│   ├── __init__.py
│   └── router_inference.py  # Calibrated {tool_name, confidence} inference helper
└── tests/
    └── test_dataset_and_notebook.py
```

## Google Colab Fine-Tuning (Tesla T4 GPU)

1. Open the notebook directly in Google Colab:
   https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb
2. Switch runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run all cells — the notebook pulls `data/*.jsonl` directly from this GitHub repo, fine-tunes `Qwen3-0.6B` with Unsloth 4-bit QLoRA (`train_on_responses_only`), fits temperature scaling on `val.jsonl`, evaluates Accuracy / Macro-F1 / ECE on `test.jsonl`, and exports LoRA / merged 16-bit / GGUF weights.

## Regenerating the Dataset & Running Tests

```bash
python scripts/generate_dataset.py
python -m unittest discover -s tests -v
```
