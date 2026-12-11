"""Comparison and evaluation helpers for LLM inference."""

from __future__ import annotations

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from utils.generation import generate_chat_response


def compare_base_and_qlora(
    messages: list[dict[str, str]],
    qlora_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 512,
) -> dict[str, str]:
    """Generate base vs. QLoRA responses for the same conversation.
    
    The ``PeftModel`` wraps the base model in place, so both passes go through,
    ``qlora_model``: once inside ``disable_adapter()`` (base model), once with
    the adapter active. Decoding is greedy (deterministic) for a fair comparison.
    
    Returns:
        Mapping ``{"Base model": ..., "QLoRA fine-tuned": ...}``, alson printed side
        by side.
    """
    with qlora_model.disable_adapter():
        base_response = generate_chat_response(
            messages=messages,
            model=qlora_model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
    lora_response = generate_chat_response(
        messages=messages,
        model=qlora_model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    responses = {"Base model": base_response, "QLora fine-tuned": lora_response}
    separator = "=" * 70
    for name, response in responses.items():
        print(f"{separator}\n{name}\n{separator}\n{response}")
    return responses


@torch.inference_mode()
def evaluate_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    max_length: int,
    batch_size: int = 4,
) -> float:
    """Compute perplexity of a model on a dataset of ``text`` rows.
    
    Perplexity = exp(mean token-level cross-entropy): lower means the model predicts
    the reference completions better. Padding positions are masked out of the loss.
    For a PeftModel, evaluate the adapter enabled (default) or inside 
    ``model.disable_adapter()`` for the base.
    
    Returns:
        The perplexity over all non-padding tokens. 
    """
    total_loss, total_tokens = 0.0, 0
    device = model.device
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]["text"]
        features = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        labels = features["input_ids"].clone()
        
        # No loss on padding
        labels[features["attention_mask"] == 0] = -100
        loss = model(**features, labels=labels).loss
        
        n_tokens = (labels != -100).sum().item()
        # HF loss is the mean over tokens; accumulate the token-weighted sum
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    return torch.exp(torch.tensor(total_loss / total_tokens)).item()    
