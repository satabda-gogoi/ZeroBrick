# ZeroBrick — Computer-Use Router SLM

| Notebook | Purpose | Link |
| :--- | :--- | :--- |
| **Train & Eval (Unsloth QLoRA)** | Fine-tune `Qwen3-0.6B` on Colab T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb) |
| **Host & Real-World Test** | Load [`devsatabda/zerobrick-router-qwen3-0.6b`](https://huggingface.co/devsatabda/zerobrick-router-qwen3-0.6b), stress-test, and expose `POST /route` API | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_host_and_test.ipynb) |

**Trained Model on Hugging Face:** https://huggingface.co/devsatabda/zerobrick-router-qwen3-0.6b

**ZeroBrick** is a compact, low-latency **Router SLM** (default: `unsloth/Qwen3-0.6B-unsloth-bnb-4bit`, `enable_thinking=False`) designed for a dual-system **Computer-Use Agent**.

It routes every incoming GUI step between two specialized execution paths:

| Route Label (`tool_name`) | Target Model | When Selected |
| :--- | :--- | :--- |
| **`fast_vision`** | Low-latency fine-tuned Qwen-VLM clicker (`skyhigh`) + click script | Direct, single-step visible GUI actions (clicking obvious buttons/icons, typing into focused fields, scrolling, simple hotkeys). |
| **`reasoning_planner`** | Slow Reasoning / Planning Model | Complex multi-step workflows, conditional tasks, buried/nested settings, or immediate escalation when `prev_status` is `not_visible` / `no_screen_change` / `click_missed`. |

## Why Logprob Confidence + Optional State Metadata?

1. **No Hallucinated Confidence Text:** The SLM generates only the route label (`fast_vision` or `reasoning_planner`). The `confidence` score (`0.0–1.0`) is computed mathematically from the **softmax over candidate token logprobs**, calibrated with **Temperature Scaling** on the validation split (`data/val.jsonl`).
2. **Intent + Execution-State Routing (50/50 Dataset Mix):** ZeroBrick leaves visual understanding to the VLM/reasoning models and routes purely on intent and lightweight runner state:
   - **Pure instructions** (standalone command), and
   - **Execution state** (`active_app`, `prev_status`: `none` / `not_visible` / `no_screen_change` / `click_missed`).

## Repository Structure

```text
ZeroBrick/
├── data/
│   ├── train.jsonl          # Training split (ChatML messages)
│   ├── val.jsonl            # Validation & temperature-scaling split
│   └── test.jsonl           # Held-out evaluation split
├── notebooks/
│   ├── zerobrick_router_qlora_unsloth.ipynb   # Train & eval (Unsloth QLoRA on T4)
│   └── zerobrick_router_host_and_test.ipynb   # Host HF model & run real-world tests
├── scripts/
│   └── generate_dataset.py  # Reproducible stratified dataset generator
├── zerobrick/
│   ├── __init__.py
│   └── router_inference.py  # Calibrated {tool_name, confidence} inference helper
└── tests/
    └── test_dataset_and_notebook.py
```

## Google Colab Notebooks (Tesla T4 GPU)

1. **Train & Eval:**
   https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_qlora_unsloth.ipynb
   Switch runtime to **T4 GPU** and run all cells to pull `data/*.jsonl`, fine-tune `Qwen3-0.6B` with Unsloth 4-bit QLoRA, evaluate on `test.jsonl`, and save/push the adapter.
2. **Host & Real-World Test:**
   https://colab.research.google.com/github/satabda-gogoi/ZeroBrick/blob/main/notebooks/zerobrick_router_host_and_test.ipynb
   Loads `devsatabda/zerobrick-router-qwen3-0.6b`, runs real-world stress tests, and starts a public `POST /route` FastAPI endpoint via Cloudflare Quick Tunnel.

## Regenerating the Dataset & Running Tests

```bash
python scripts/generate_dataset.py
python -m unittest discover -s tests -v
```
