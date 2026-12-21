"""Held-out perplexity. Run it on the base model AND the DAPT model to quantify the gain."""
import json
import math
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def perplexity(model, dataset, device, batch_size=4, amp=False) -> dict:
    model.eval()
    total_nll, total_tok = 0.0, 0
    for batch in DataLoader(dataset, batch_size=batch_size):
        ids = batch["input_ids"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=ids).logits
        nll = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
        total_nll += nll.item(); total_tok += ids[:, 1:].numel()
    mean = total_nll / max(1, total_tok)
    return {"val_loss": mean, "perplexity": math.exp(mean), "tokens": total_tok}


def evaluate(cfg, model_path: Optional[str] = None) -> dict:
    """Perplexity on every held-out set: val_domain (should drop) and val_replay (must NOT rise = no forgetting).
    eval.device_map=auto shards a model that does not fit one GPU across the visible GPUs."""
    from transformers import AutoModelForCausalLM
    from .data import PackedDataset
    from .utils import get_device, get_dtype
    path = model_path or cfg.model.name_or_path
    dm = cfg.eval.device_map
    model = AutoModelForCausalLM.from_pretrained(path, dtype=get_dtype(cfg.eval.dtype),
                                                 trust_remote_code=cfg.model.trust_remote_code,
                                                 **({"device_map": dm} if dm else {}))
    if not dm:
        model = model.to(get_device())
    device = next(model.parameters()).device
    r = {"model": path}
    for role in ("domain", "replay"):
        p = Path(cfg.data.output_dir) / f"val_{role}.npy"
        if p.exists():
            r[role] = perplexity(model, PackedDataset(p), device, int(cfg.eval.batch_size))
    label = "_".join(Path(path).parts[-2:]).replace("/", "_")
    out = Path(cfg.eval.report_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f"perplexity_{label}.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
    return r
