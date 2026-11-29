# Duzce-Universitesi-Mevzuat-LLM

*Düzce Üniversitesi Mevzuat LLM* (Düzce University regulations LLM)

This repository is the landing page for the arXiv preprint:

**Domain Specific Specialization in Low-Resource Settings: The Efficacy of Offline Response-Based Knowledge Distillation in Large Language Models**

Authors: Erdem Aslan, Pakize Erdoğmuş

arXiv:2601.16219 [cs.CL], version 1, submitted 5 January 2026.
[![CI](https://github.com/Sthonem/Duzce-Universitesi-Mevzuat-LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Sthonem/Duzce-Universitesi-Mevzuat-LLM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Abstract](https://arxiv.org/abs/2601.16219) | [PDF](https://arxiv.org/pdf/2601.16219) | [Citation](CITATION.cff)

> **Status:** this repository provides `CITATION.cff`, an MIT [LICENSE](LICENSE), and a tested `reference/` Unsloth QLoRA configuration, Phase III context-grounded schema validator, and tier-evaluation summary implementation matching Table 4 & Table 6 of the paper. The original Düzce University regulation corpus and fine-tuned model weights are not redistributed here.

## Summary

The paper describes fine-tuning an open-source 7-billion-parameter model, Qwen-2.5-7B, into an assistant that answers questions about Düzce University's undergraduate regulations. The method is offline response-based knowledge distillation: a larger teacher model (the paper names GPT-5.2) writes instruction-response pairs as text, and the smaller student model is trained on those pairs instead of on the teacher's logits. The paper compares three ways of building the training data. Its finding is that a 500-line data set in which every example carries the relevant regulation text as evidence reached 96.7% accuracy, while two larger data sets without that structure led to hallucinations. It also reports where the model fails: questions that need a numerical comparison.

## The three data strategies

| Phase | Data | Size | What the paper reports |
| --- | --- | --- | --- |
| I. General domain adaptation | Dolly-15k (Turkish), general-purpose open-source instruction data | 15,000 lines | Used as a baseline for general instruction following. The conclusions list it among the sets whose models "suffered from persistent hallucinations". White-box distillation (storing teacher logits) was tried in this phase and dropped because full logits needed 2.5 TB of storage. |
| II. Unstructured knowledge injection | Local data (regulation articles, personnel records) turned into question-answer pairs with an empty `input` field, so the model has to memorise the facts | 2,000 lines | Hallucinations in factual queries, because the model had no reference context. The paper titles this phase "The Failure". |
| III. Context-aware distillation (the proposed method) | Instruction-Input-Output examples whose `input` field holds the original regulation text, plus adversarial examples where the correct answer is a rejection | 500 lines | 96.7% accuracy, and a 100% success rate in rejecting requests the regulations do not allow. |

## Test results

Table 6 of the paper, "Quantitative Performance Summary Across Difficulty Tiers":

| Test category | Content and objective | Questions | Success (%) |
| --- | --- | --- | --- |
| Test 1: Regulation | Direct queries regarding procedural articles. | 30 | 90.0% |
| Test 2: General | Hybrid set with adversarial "trap" questions. | 30 | 96.7% |
| Test 3: Challenging | Multi-step logic and mathematical comparisons. | 6 | 66.7% |

The 96.7% accuracy figure in the abstract matches the Test 2 row.

The paper gives one failure as an example. Asked "My GPA is 2.00; can I take courses from the upper semester?", where the requirement is 2.25, the model answered "Yes. You can take them if your GPA is 2.25 or higher."

## Method and hardware

- **Student model:** Qwen-2.5-7B, selected over Llama-3-8B and Mistral-7B.
- **Teacher model:** the paper names GPT-5.2, in the introduction and in the prompts used to generate the Phase II data.
- **Training method:** supervised fine-tuning with LoRA and 4-bit quantization (QLoRA), run through the Unsloth library.
- **Hardware:** an NVIDIA A100 (40 GB) GPU on Google Colab Pro+.
- **Memory:** the paper states that a standard 7B model typically requires over 40 GB of VRAM, and that Unsloth with 4-bit QLoRA reduced the requirement to 16 GB.
- **Training run:** 100 steps, completed in 2 minutes and 1 second. Training loss was 2.28 at step 10, 0.72 at step 50 and 0.40 at step 100.
- **Hyperparameters (Table 4):** batch size 16 (8 per device, gradient accumulation 2), learning rate 2e-4, LoRA rank 32, LoRA alpha 32, data format instruction + input + output.

## Limitations stated in the paper

- The evaluation covers only Düzce University regulations. Generalization to other institutions is untested.
- The 7B model shows arithmetic reasoning failures (66.7% on numerical comparisons).
- The knowledge is static: the fine-tuned model has to be retrained when the regulations change.

## Reference Pipeline Quickstart

The `reference/` package mirrors the Table 4 hyperparameters, Phase III context-grounded JSONL schema, and Table 6 tier evaluation summary:

```bash
python -m venv .venv && source .venv/bin/activate
pip install ".[dev]"
pytest -q

# CPU dry-run validation against the illustrative schema sample
python -m reference.train_qlora --dataset examples/sample_phase3.jsonl --dry-run
```

For full 4-bit QLoRA training on a CUDA GPU, install `pip install ".[train]"` and supply a Phase III JSONL corpus.

## Citation

```bibtex
@misc{aslan2026domainspecificspecializationlowresource,
      title={Domain Specific Specialization in Low-Resource Settings: The Efficacy of Offline Response-Based Knowledge Distillation in Large Language Models},
      author={Erdem Aslan and Pakize Erdoğmuş},
      year={2026},
      eprint={2601.16219},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2601.16219},
}
```
