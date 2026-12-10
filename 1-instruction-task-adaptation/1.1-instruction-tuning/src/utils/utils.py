import subprocess
import torch

# Check GPU Memory
def get_gpu_memory():
    """
    Returns GPU memory information as a dict.
    Values are in GB.
    """
    # Try PyTorch first (most accurate for free memory)
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used = total - free
            return {
                "total_gb": round(total / 1024**3, 2),
                "used_gb": round(used / 1024**3, 2),
                "free_gb": round(free / 1024**3, 2),
                "source": "torch"
            }
    except Exception:
        pass

    # Fallback to nvidia-smi
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits"
            ],
            encoding="utf-8"
        )
        total, used, free = map(int, output.strip().split(","))
        return {
            "total_gb": round(total / 1024, 2),
            "used_gb": round(used / 1024, 2),
            "free_gb": round(free / 1024, 2),
            "source": "nvidia-smi"
        }
    except Exception:
        return {
            "error": "No GPU detected or required tools not available"
        }

def generate_chat_response(
    messages,
    model,
    tokenizer,
    device="cuda",
    max_new_tokens=512,
    temperature=0.3,
    top_p=0.85,
    top_k=50,
    no_repeat_ngram_size=3,
):
    """
    Generate a chat response from a chat-tuned Hugging Face model.

    Args:
        messages (list): Chat messages in OpenAI format
        model (torch.nn.Module): Model to use for generation (e.g. LoRA-wrapped model)
        tokenizer: Corresponding tokenizer
        device (str): 'cuda' or 'cpu'
        max_new_tokens (int): Number of tokens to generate
        temperature (float): Sampling temperature
        top_p (float): Nucleus sampling
        top_k (int): Top-k sampling
        no_repeat_ngram_size (int): Prevent repeated phrases

    Returns:
        str: Assistant response text
    """

    # Build chat prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        max_length=2048,
        truncation=True
    ).to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

    # Decode ONLY newly generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


