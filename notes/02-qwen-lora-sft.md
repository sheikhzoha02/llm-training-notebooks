# Qwen LoRA supervised fine-tuning

Notebook: [`notebooks/train_qwen.ipynb`](../notebooks/train_qwen.ipynb)

This notebook fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` on three question-answer examples. It is **Qwen LLM fine-tuning**, not training from scratch.

## What each library does

| Piece | Role |
|---|---|
| **Qwen** | The pretrained LLM |
| **`transformers`** | Loads Qwen, tokenizes text, and runs the model |
| **`peft` / LoRA** | Adds small trainable adapters |
| **`trl` / `SFTTrainer`** | Runs supervised fine-tuning and computes the loss |
| **`datasets`** | Holds the training examples |
| **`torch`** | GPU math, gradients, and optimizer updates |

`transformers` is the loader and runtime. These two lines come from it:

```python
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16)
```

Without `transformers`, the notebook could not download or run Qwen.

## Training examples

Each example is a short chat:

```python
{"role": "user", "content": "What is SCD2?"}
{"role": "assistant", "content": "SCD2 keeps history. ..."}
```

The model is trained to produce the assistant text after the user text.

Three examples are enough for a first Colab run. With many epochs, the model mostly memorizes these answers.

## LoRA

LoRA freezes the original Qwen weights and trains small adapter matrices on attention layers:

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`

Inside each projection:

```text
output = W x + LoRA(x)
         ↑ frozen   ↑ trainable
```

`r=8` is the adapter rank. `lora_alpha=16` scales the adapter update. Only the LoRA matrices change during training.

## Next-token probabilities and loss

The trainer turns each chat into one token sequence. At every scored position, the model predicts the next token.

Example:

```text
seen:         What is SCD2? SCD2 keeps
ground truth: history
```

The model outputs a probability for every vocabulary token. The ground truth is the **actual next token** from the training answer.

Loss for one position is cross-entropy, also called negative log-likelihood:

```text
loss = -log(P(true next token))
```

If `P(history) = 0.10`, loss is high. If later `P(history) = 0.80`, loss is low.

The printed training loss is the average of this value over the scored tokens.

There is no separate “correct probability distribution” in the dataset. The dataset only supplies the true next tokens. Training pushes probability onto those tokens.

## One training step

```text
current LoRA + frozen Qwen
  → attention with LoRA-corrected Q/K/V/O
  → next-token probabilities
  → loss vs the true next token
  → gradients for LoRA only
  → optimizer updates the adapter matrices
  → repeat
```

At the start, loss is usually higher because the model has not yet learned the example answers. As the true tokens become more probable, loss falls.

## After training

`trainer.train()` updates the adapters. `trainer.save_model("qwen25-lora")` saves the LoRA weights, not a full second copy of Qwen.

A successful run should answer the training questions in the short wording from the examples, for example:

```text
Staging, then Core, then Datamart.
Oracle and DB2.
```

A question that was not in training, such as `What is SCD1?`, may still get a generic answer. That is expected with only three examples.
