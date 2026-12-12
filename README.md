# Fine-tuning a small LLM with LoRA — Code Explainer

This is my first fine-tuning project. I took a small model (Qwen 2.5 0.5B)
and trained it to do one job well: look at a code snippet and explain it in
one plain sentence.

I used LoRA so the whole thing runs on a free Colab T4. Instead of retraining
the full 494M-parameter model, LoRA freezes it and trains a tiny adapter
(~540K params, about 0.1%). The final adapter is only ~2 MB.

## Why

The base model already explains code, but it rambles and sometimes makes up
details that aren't in the code. I wanted short, accurate explanations and a
consistent style — a good use case for fine-tuning instead of prompting.

## Before vs after

Same model, same question (`def add(a, b): return a + b`):

**Before** — long, and invented an `isinstance` check and a `TypeError` that
don't exist in the code.

**After** — "Takes two numbers and returns their sum."

It also held up on code it never saw during training, so it learned the style,
not just the examples.

## Stack

- Google Colab (free T4 GPU)
- Hugging Face transformers, PEFT, datasets
- Base model: Qwen/Qwen2.5-0.5B-Instruct

## Training setup

- 50 hand-written code → explanation examples
- LoRA: r=8, alpha=16, target q_proj + v_proj
- 3 epochs, batch size 4, lr 2e-4
- Training loss dropped ~1.33 → 1.06

## Model

Adapter is on the Hub: https://huggingface.co/Rizz342/code-explainer-lora

## Notebook

Full walkthrough: [code-explainer-lora.ipynb](https://github.com/RIZWAN1428/model-finetune-lora/blob/main/code-explainer-lora.ipynb)

## Next

- Generate more training data with the Groq API and retrain
- Add proper evaluation (text metrics / LLM-as-judge)
