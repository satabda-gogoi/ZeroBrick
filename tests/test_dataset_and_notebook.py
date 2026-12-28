"""Verification tests for ZeroBrick dataset, inference math, and Colab notebook."""

from __future__ import annotations

import ast
import json
import unittest
from collections import Counter
from pathlib import Path

from zerobrick.router_inference import format_router_user_prompt, softmax_with_temperature

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "zerobrick_router_qlora_unsloth.ipynb"
VALID_LABELS = {"fast_vision", "reasoning_planner"}


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class DatasetTests(unittest.TestCase):
    def test_splits_exist_and_valid_schema(self) -> None:
        splits = {name: _load_jsonl(DATA_DIR / f"{name}.jsonl") for name in ("train", "val", "test")}
        self.assertGreaterEqual(len(splits["train"]), 1000)
        self.assertGreaterEqual(len(splits["val"]), 120)
        self.assertGreaterEqual(len(splits["test"]), 120)

        for name, rows in splits.items():
            counts = Counter()
            for row in rows:
                self.assertIn(row["label"], VALID_LABELS, f"Invalid label in {name}")
                msgs = row["messages"]
                self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
                self.assertEqual(msgs[2]["content"], row["label"])
                self.assertTrue(msgs[1]["content"].strip())
                counts[row["label"]] += 1

            # Ensure near-50/50 balance in every split
            ratio = min(counts.values()) / max(counts.values())
            self.assertGreaterEqual(ratio, 0.90, f"Class imbalance in {name}: {counts}")

    def test_no_group_or_prompt_leakage(self) -> None:
        splits = {name: _load_jsonl(DATA_DIR / f"{name}.jsonl") for name in ("train", "val", "test")}
        groups = {name: {r["group_key"] for r in rows} for name, rows in splits.items()}
        prompts = {
            name: {r["messages"][1]["content"].strip() for r in rows}
            for name, rows in splits.items()
        }

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertEqual(groups[a] & groups[b], set(), f"Group leakage between {a} and {b}")
            self.assertEqual(prompts[a] & prompts[b], set(), f"Prompt leakage between {a} and {b}")


class InferenceMathTests(unittest.TestCase):
    def test_softmax_with_temperature(self) -> None:
        probs_t1 = softmax_with_temperature([2.0, 0.0], temperature=1.0)
        probs_t2 = softmax_with_temperature([2.0, 0.0], temperature=2.0)
        self.assertAlmostEqual(sum(probs_t1), 1.0, places=6)
        self.assertAlmostEqual(sum(probs_t2), 1.0, places=6)
        self.assertGreater(probs_t1[0], probs_t2[0])

        with self.assertRaises(ValueError):
            softmax_with_temperature([1.0, 0.0], temperature=0.0)

    def test_format_router_user_prompt(self) -> None:
        plain = format_router_user_prompt("Click Save")
        self.assertEqual(plain, "Click Save")

        with_state = format_router_user_prompt(
            "Click Export",
            active_app="Adobe Acrobat",
            prev_status="not_visible",
            visible_ui_hints=["File", "Edit"],
        )
        self.assertIn("prev_status: not_visible", with_state)
        self.assertIn("visible_ui_hints: File, Edit", with_state)


class NotebookTests(unittest.TestCase):
    def test_notebook_valid_json_and_python_syntax(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "T4")

        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 8)

        for idx, cell in enumerate(code_cells):
            lines = []
            for raw_line in cell["source"]:
                stripped = raw_line.lstrip()
                indent = raw_line[: len(raw_line) - len(stripped)]
                # Skip cell magics, replace shell/line magics with pass to preserve block indentation
                if stripped.startswith("%%"):
                    continue
                if stripped.startswith(("!", "%")):
                    lines.append(f"{indent}pass\n")
                    continue
                lines.append(raw_line)
            code_src = "".join(lines)
            try:
                ast.parse(code_src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in notebook code cell {idx}: {exc}")


if __name__ == "__main__":
    unittest.main()
