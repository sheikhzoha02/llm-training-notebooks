# LLM basics

## What LLM means

**LLM** means **Large Language Model**.

It is a neural network trained on a large amount of text so it can read and write language.

- **Large**: many parameters. `Qwen2.5-0.5B-Instruct` has about 0.5 billion. Larger models have billions or more.
- **Language**: it works with text such as questions, answers, code, and documents.
- **Model**: a trained system that predicts the next token from the tokens so far.

The core skill is next-token prediction. Given:

```text
What is SCD2?
```

the model predicts a continuation one token at a time until the answer is complete.

## Generative models

A **generative model** creates new content, such as text, images, audio, or code.

It learns patterns from training data, then produces output that follows those patterns.

An LLM is a generative model for language. When asked `What is SCD2?`, it generates an answer token by token. It does not paste a stored sentence from a database.

```text
What is SCD2?
→ SCD2
→ keeps
→ history
→ .
```

A classifier chooses a label, for example spam or not spam. A generative model produces content, for example a full written answer.

## Training from scratch vs fine-tuning

**From scratch**

```text
random weights
  → read a large text corpus
  → learn next-token prediction
  → a new base LLM
```

The model starts with no language knowledge. It has to learn spelling, grammar, facts, and style from data.

**Fine-tuning**

```text
already trained model, such as Qwen
  → show task examples
  → update some or all weights
  → a model adapted to that task
```

Fine-tuning starts from a model that already knows language. The new training only adapts it.

Most practical work follows this path:

```text
1. A base LLM is trained from scratch     ← expensive
2. The base model is instruction-tuned    ← becomes a chat model
3. You fine-tune it on your task          ← LoRA notebook in this repo
```

## Small models

A small LLM has fewer parameters and can run on modest hardware.

```text
tiny teaching model     millions of parameters
small LLM               hundreds of millions, like Qwen 0.5B
medium / large LLM      billions or more
```

This repo uses both ends of the learning path:

- a tiny model trained from scratch, to show the full loop
- a small pretrained Qwen model, fine-tuned with LoRA
