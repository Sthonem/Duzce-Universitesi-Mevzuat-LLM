"""Training hyperparameters matching Table 4 of arXiv:2601.16219."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QLoRAConfig:
    """Unsloth 4-bit QLoRA configuration reported in Table 4."""

    model_name: str = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    load_in_4bit: bool = True
    lora_r: int = 32
    lora_alpha: int = 32
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    max_steps: int = 100
    max_seq_length: int = 2048
    seed: int = 42

    @property
    def effective_batch_size(self) -> int:
        """Return total batch size across gradient accumulation steps."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def validate(self) -> None:
        """Validate parameter ranges and invariants."""
        if not self.model_name.strip():
            raise ValueError("model_name must be a non-empty identifier")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_r and lora_alpha must be positive integers")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.per_device_train_batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("batch size and gradient accumulation steps must be positive")
        if self.max_steps <= 0 or self.max_seq_length <= 0:
            raise ValueError("max_steps and max_seq_length must be positive")
