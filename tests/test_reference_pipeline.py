"""Tests for the reference QLoRA configuration, dataset schema, and evaluation summary."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from reference.config import QLoRAConfig
from reference.dataset_schema import (
    DistillationExample,
    format_alpaca_prompt,
    load_jsonl,
    validate_phase3_dataset,
)
from reference.eval_metrics import EvalRecord, summarize_tiers
from reference.train_qlora import main as train_cli_main


def test_qlora_config_matches_table4_defaults() -> None:
    cfg = QLoRAConfig()
    cfg.validate()
    assert cfg.lora_r == 32
    assert cfg.lora_alpha == 32
    assert cfg.learning_rate == pytest.approx(2e-4)
    assert cfg.effective_batch_size == 16
    assert cfg.max_steps == 100


def test_qlora_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        QLoRAConfig(lora_r=0).validate()
    with pytest.raises(ValueError):
        QLoRAConfig(learning_rate=-1e-4).validate()


def test_validate_phase3_accepts_sample_jsonl() -> None:
    sample_path = Path(__file__).resolve().parents[1] / "examples" / "sample_phase3.jsonl"
    examples = load_jsonl(sample_path)
    assert validate_phase3_dataset(examples) == 4


def test_validate_phase3_rejects_empty_input_phase2_style() -> None:
    phase2_like = [
        DistillationExample(
            instruction="GANO alt sınırı nedir?",
            input="",
            output="2.25",
            category="regulation",
        )
    ]
    with pytest.raises(ValueError, match="non-empty input evidence"):
        validate_phase3_dataset(phase2_like)


def test_format_alpaca_prompt_contains_all_sections() -> None:
    ex = DistillationExample(
        instruction="Question?",
        input="Regulation article text.",
        output="Grounded answer.",
    )
    prompt = format_alpaca_prompt(ex)
    assert "### Instruction:\nQuestion?" in prompt
    assert "### Input:\nRegulation article text." in prompt
    assert "### Response:\nGrounded answer." in prompt


def test_summarize_tiers_computes_accuracy_and_refusal_rate() -> None:
    records = (
        [EvalRecord("regulation", True) for _ in range(27)]
        + [EvalRecord("regulation", False) for _ in range(3)]
        + [EvalRecord("general", True, is_adversarial=(i < 5)) for i in range(29)]
        + [EvalRecord("general", False)]
        + [EvalRecord("challenging", True) for _ in range(4)]
        + [EvalRecord("challenging", False) for _ in range(2)]
    )
    summary = summarize_tiers(records)
    assert summary["total"] == 66
    assert summary["passed"] == 60
    assert summary["adversarial_total"] == 5
    assert summary["adversarial_rejection_rate"] == 1.0
    tiers = summary["tiers"]
    assert tiers["regulation"]["accuracy"] == pytest.approx(0.9)
    assert tiers["general"]["accuracy"] == pytest.approx(0.9667, abs=1e-4)
    assert tiers["challenging"]["accuracy"] == pytest.approx(0.6667, abs=1e-4)


def test_cli_dry_run_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = tmp_path / "phase3.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "instruction": "Soru?",
                "input": "Madde metni.",
                "output": "Cevap.",
                "category": "regulation",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc = train_cli_main(["--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "[dry_run_ok]" in captured
    assert "examples=1" in captured
