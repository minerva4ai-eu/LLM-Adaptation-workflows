"""Text generation helpers with Transformers/Torch ecosystem."""

from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

MAX_INPUT_TOKENS = 2048


def generate_chat_response(
    messages: list[dict[str, str]],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 512,
    temperature: float = 0.3,
    top_p: float = 0.85,
    top_k: int = 50,
    no_repeat_ngram_size: int = 3,
) -> str:
    """Generate an assistant response from a chat-tuned Hugging Face model.
    
    Args:
        messages: Chat history in OpenAI format (``{"role", "content"}`` dicts),
            ending with a user turn.
        model: Generation model, e.g. a LoRA-wrapped causal LM.
        tokenizer: The model's tokenizer (must have a chat template).
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperatur; ``<= 0`` disables sampling (greedy
            decoding, other sampling args ignored).
        top_p: Nucleus sampling cutoff.
        top_k: Top-k sampling cutoff.
        no_repeat_ngram_size: Blocks repeated n-grams during generation.
        
    Returns:
        The decoded assistant response, stripped of whitespace.
    """
    # The chat template produces the exact tokenization the model was trained on;
    inputs: dict[str, torch.Tensor] = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    do_sample = temperature > 0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "no_repeat_ngram_size": no_repeat_ngram_size,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    
    # Slice off the prompt tokens to keep only the completion
    generated = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
