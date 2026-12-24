# Tiny LLM from scratch

Notebook: [`notebooks/tiny_llm_from_scratch.ipynb`](../notebooks/tiny_llm_from_scratch.ipynb)

This notebook trains a very small GPT from **random weights**. It does not load Qwen. The model learns next-character prediction from Tiny Shakespeare, then generates text.

## Big picture

```text
Shakespeare text
  → characters become integer tokens
  → model predicts the next character
  → loss compares that prediction with the true next character
  → optimizer updates every weight
  → after training, the model generates Shakespeare-like text
```

This is the same core loop as a large LLM. Only the size is tiny.

## Step 1. Import and choose a device

The notebook loads PyTorch and uses the Colab GPU when CUDA is available.

## Step 2. Load training text

The model needs examples of language. This notebook downloads Tiny Shakespeare, one long text file. That file is the entire training corpus.

The model can only learn patterns that appear in this text: speaker names, line breaks, spelling, and common character sequences.

## Step 3. Character tokenizer

The model cannot read letters. It needs numbers.

This notebook uses a simple tokenizer:

```text
one token = one character
```

- `stoi` maps a character to an integer ID
- `itos` maps an ID back to a character

The full text becomes one long tensor of IDs:

```text
train_data = first 90% of the tokens
val_data   = last 10% of the tokens
```

Train data updates weights. Validation data is held out, so you can check whether the model is learning general patterns.

## Step 4. Hyperparameters

| Setting | Value | Meaning |
|---|---|---|
| `block_size` | 128 | Maximum previous characters the model can look at |
| `n_embd` | 128 | Width of each token vector |
| `n_head` | 4 | Number of attention heads |
| `n_layer` | 4 | Number of transformer blocks |
| `batch_size` | 64 | Text chunks per update |
| `max_iters` | 3000 | Number of weight updates |
| `learning_rate` | 3e-4 | Size of each optimizer update |

## Step 5. Training batches

Each example is a window of tokens:

- `x` is the input sequence
- `y` is the same sequence shifted by one character

```text
x:  ROMEO
y:  OMEO:
```

At every position, `y` is the true next character. That is the ground truth.

## Step 6. Tiny GPT model

The network has:

1. token embeddings and position embeddings
2. transformer blocks with causal self-attention
3. a final linear layer that scores every vocabulary character

Causal attention means a position can only look at earlier tokens. That is required for next-token prediction.

All weights start random.

If targets are given, the model computes:

```text
cross-entropy = average of -log(P(true next character))
```

Generation writes one character at a time: predict probabilities, sample a character, append it, and repeat.

## Step 7. Generate before training

The untrained model is asked to continue from `ROMEO:`. Because the weights are random, the output should look like noise. That is the baseline.

## Step 8. Loss before training

At the start, loss is usually close to `ln(vocab_size)`. A random model spreads probability across all characters, so the true next character gets only a small probability.

## Step 9. Train

Each step:

1. sample a batch of text chunks
2. predict next-character probabilities
3. compute cross-entropy against the true next characters
4. backpropagate
5. update every weight with AdamW

Unlike the Qwen notebook, nothing is frozen. There is no LoRA and no pretrained model.

Loss should fall over 3000 steps. Falling validation loss means the model is doing better on held-out text, not only on the training slice.

## Step 10. Plot the loss

A downward curve means the true next characters are getting higher probability.

## Step 11. Generate after training

The same generator now runs with trained weights. The output should look more structured than the untrained sample: speaker names, line breaks, and more word-like text. It will still make mistakes. The model is tiny and trained briefly.

## Step 12. Save

The notebook saves weights, config, tokenizer maps, and loss history to `tiny_llm_from_scratch.pt`.

## How this differs from Qwen fine-tuning

| | Tiny LLM notebook | Qwen LoRA notebook |
|---|---|---|
| Start | random weights | pretrained Qwen |
| Tokenizer | characters | Qwen subword tokenizer |
| What is trained | every weight | only LoRA adapters |
| Data | raw Shakespeare text | a few question-answer pairs |
| Goal | learn to continue text | learn the example answers |

Both use next-token prediction and cross-entropy. The tiny notebook shows how an LLM is trained from zero. The Qwen notebook shows how an existing LLM is adapted.
