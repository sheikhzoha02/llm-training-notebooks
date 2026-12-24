# LLM Training Notebooks

Colab notebooks and study notes for learning how language models are trained.

This repo starts with two experiments:

1. **Fine-tune a small pretrained LLM** with LoRA (`Qwen2.5-0.5B-Instruct`)
2. **Train a tiny GPT from scratch** on raw text

More Colab notebooks can be added under `notebooks/`.

## Notebooks

| Notebook | What it does |
|---|---|
| [`notebooks/train_qwen.ipynb`](notebooks/train_qwen.ipynb) | LoRA supervised fine-tuning of Qwen on a few instruction examples |
| [`notebooks/tiny_llm_from_scratch.ipynb`](notebooks/tiny_llm_from_scratch.ipynb) | Character-level GPT trained from random weights |

Open either notebook in [Google Colab](https://colab.research.google.com) and use a T4 GPU runtime.

## Notes

| Note | Topic |
|---|---|
| [`notes/01-llm-basics.md`](notes/01-llm-basics.md) | What an LLM is, generative models, and training from scratch vs fine-tuning |
| [`notes/02-qwen-lora-sft.md`](notes/02-qwen-lora-sft.md) | Qwen LoRA fine-tuning, next-token loss, and the training loop |
| [`notes/03-tiny-llm-from-scratch.md`](notes/03-tiny-llm-from-scratch.md) | Step-by-step explanation of the tiny from-scratch notebook |

## Suggested order

1. Read `notes/01-llm-basics.md`
2. Run `notebooks/tiny_llm_from_scratch.ipynb` and read `notes/03-tiny-llm-from-scratch.md`
3. Run `notebooks/train_qwen.ipynb` and read `notes/02-qwen-lora-sft.md`
