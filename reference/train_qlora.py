"""CLI entrypoint for Unsloth 4-bit QLoRA distillation (arXiv:2601.16219 Table 4)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from .config import QLoRAConfig
from .dataset_schema import format_alpaca_prompt, load_jsonl, validate_phase3_dataset


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for training and dry-run validation."""
    parser = argparse.ArgumentParser(
        description="Run or dry-run Unsloth QLoRA fine-tuning on Phase III JSONL data."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to Phase III instruction-input-output JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/qwen25-7b-mevzuat"),
        help="Directory for checkpoints and LoRA adapters.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and Phase III dataset without loading GPU/Unsloth.",
    )
    return parser


def run_pipeline(
    dataset_path: Path,
    output_dir: Path,
    dry_run: bool = False,
    config: QLoRAConfig | None = None,
) -> dict[str, object]:
    """Validate configuration/dataset and optionally run Unsloth SFTTrainer."""
    cfg = config or QLoRAConfig()
    cfg.validate()
    examples = load_jsonl(dataset_path)
    validated_count = validate_phase3_dataset(examples)
    formatted = [format_alpaca_prompt(ex) for ex in examples]

    summary: dict[str, object] = {
        "status": "dry_run_ok" if dry_run else "trained",
        "model_name": cfg.model_name,
        "effective_batch_size": cfg.effective_batch_size,
        "max_steps": cfg.max_steps,
        "examples_validated": validated_count,
        "output_dir": str(output_dir),
    }

    if dry_run:
        return summary

    # Lazy-import GPU/training dependencies so CPU dry-runs and CI stay lightweight.
    try:
        from datasets import Dataset
        from transformers import TrainingArguments
        from trl import SFTTrainer
        from unsloth import FastLanguageModel, is_bfloat16_supported
    except ImportError as exc:
        raise RuntimeError(
            "Training requires optional '[train]' dependencies (unsloth, trl, datasets, transformers) "
            "and a CUDA GPU environment."
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        dtype=None,
        load_in_4bit=cfg.load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )

    train_dataset = Dataset.from_dict({"text": formatted})
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        args=TrainingArguments(
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            warmup_steps=5,
            max_steps=cfg.max_steps,
            learning_rate=cfg.learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            seed=cfg.seed,
            output_dir=str(output_dir),
        ),
    )
    trainer.train()
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning zero exit code on success."""
    args = build_parser().parse_args(argv)
    result = run_pipeline(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    print(
        f"[{result['status']}] model={result['model_name']} "
        f"examples={result['examples_validated']} effective_batch={result['effective_batch_size']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
