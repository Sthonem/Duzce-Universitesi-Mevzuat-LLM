"""Dataset schema, validation, and prompt formatting for Phase III distillation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

ALLOWED_CATEGORIES = frozenset({"regulation", "general", "adversarial"})


@dataclass(frozen=True)
class DistillationExample:
    """Single instruction-input-output training record."""

    instruction: str
    input: str
    output: str
    category: str = "regulation"
    is_adversarial: bool = False


def load_jsonl(path: str | Path) -> list[DistillationExample]:
    """Load JSONL records into DistillationExample instances."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset file not found: {src}")

    examples: list[DistillationExample] = []
    with src.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc

            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at line {line_no}")

            examples.append(
                DistillationExample(
                    instruction=str(payload.get("instruction", "")),
                    input=str(payload.get("input", "")),
                    output=str(payload.get("output", "")),
                    category=str(payload.get("category", "regulation")),
                    is_adversarial=bool(payload.get("is_adversarial", False)),
                )
            )
    if not examples:
        raise ValueError(f"Dataset file contains no examples: {src}")
    return examples


def validate_phase3_dataset(examples: Iterable[DistillationExample]) -> int:
    """Verify every Phase III record has non-empty instruction, input evidence, and output."""
    count = 0
    for idx, ex in enumerate(examples):
        count += 1
        if not ex.instruction.strip():
            raise ValueError(f"Example {idx}: instruction must not be empty")
        if not ex.input.strip():
            raise ValueError(
                f"Example {idx}: Phase III context-aware examples require non-empty input evidence"
            )
        if not ex.output.strip():
            raise ValueError(f"Example {idx}: output must not be empty")
        if ex.category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Example {idx}: unknown category {ex.category!r}; expected one of {sorted(ALLOWED_CATEGORIES)}"
            )
    if count == 0:
        raise ValueError("Dataset must contain at least one example")
    return count


def format_alpaca_prompt(example: DistillationExample) -> str:
    """Format an example into an Alpaca-style instruction-input-output training string."""
    return (
        "### Instruction:\n"
        f"{example.instruction.strip()}\n\n"
        "### Input:\n"
        f"{example.input.strip()}\n\n"
        "### Response:\n"
        f"{example.output.strip()}"
    )
