"""Turn a trained (possibly sharded) model into a plain Hugging Face checkpoint that TAFT / AutoModel can load.

In-process (end of training) gathering by strategy:
  single / ddp : state dict of rank 0 (LoRA is merged first)
  fsdp         : full state dict gathered to rank 0 (checkpoints during training stay sharded)
  deepspeed    : ZeRO checkpoint consolidated to fp32 by Lightning's own utility
Anything that fails keeps the Lightning checkpoint and tells you how to export it later (scripts/export_hf.py).
"""
import json
import shutil
from pathlib import Path

from .utils import get_dtype

PREFIX = "model."


def _strip(sd: dict) -> dict:
    return {(k[len(PREFIX):] if k.startswith(PREFIX) else k): v for k, v in sd.items()}


def write_hf(sd: dict, cfg, out_dir, max_shard_bytes: int = 5_000_000_000) -> Path:
    """Write safetensors shards + index + config/tokenizer/generation config. Runs on one process."""
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name, dtype = cfg.model.name_or_path, get_dtype(cfg.train.export_dtype)
    conf = AutoConfig.from_pretrained(name, trust_remote_code=cfg.model.trust_remote_code)
    if getattr(conf, "tie_word_embeddings", False):
        sd = {k: v for k, v in sd.items() if k != "lm_head.weight"}
    shards, cur, size = [], {}, 0
    for k, v in sd.items():
        v = v.detach().to("cpu", dtype).contiguous()
        nb = v.numel() * v.element_size()
        if cur and size + nb > max_shard_bytes:
            shards.append(cur); cur, size = {}, 0
        cur[k] = v; size += nb
    if cur:
        shards.append(cur)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards, 1):
        fname = "model.safetensors" if len(shards) == 1 else f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(out / fname), metadata={"format": "pt"})
        for k, v in shard.items():
            weight_map[k] = fname; total += v.numel() * v.element_size()
    if len(shards) > 1:
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    conf.save_pretrained(out)
    AutoTokenizer.from_pretrained(name, trust_remote_code=cfg.model.trust_remote_code).save_pretrained(out)
    try:
        GenerationConfig.from_pretrained(name).save_pretrained(out)
    except Exception:  # noqa: BLE001  (not every model ships one)
        pass
    return out


def _load_ckpt_state(path: Path) -> dict:
    import torch
    if path.is_file():                                 # single/ddp/fsdp-full .ckpt, or a *.consolidated file
        return _strip(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    if (path / "checkpoint").exists():                 # DeepSpeed ZeRO checkpoint directory
        from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict
        tmp = path.parent / (path.name + ".fp32.ckpt")
        convert_zero_checkpoint_to_fp32_state_dict(path, tmp)
        sd = _strip(torch.load(tmp, map_location="cpu", weights_only=False)["state_dict"])
        tmp.unlink(missing_ok=True)
        return sd
    raise ValueError(f"{path}: sharded FSDP directory. First run  python -m lightning.pytorch.utilities."
                     f"consolidate_checkpoint {path}  then pass ckpt_path={path}.consolidated")


def export_from_checkpoint(cfg, ckpt_path, out_dir) -> Path:
    return write_hf(_load_ckpt_state(Path(ckpt_path)), cfg, out_dir)


def export_hf(trainer, module, cfg, out_dir, final_ckpt: Path):
    """Collective: call on every rank. Returns the export dir, or None if it failed (checkpoint is kept)."""
    name = cfg.trainer.strategy
    try:
        sd = None
        if name in ("single", "ddp"):
            if trainer.is_global_zero:
                m = module.model.merge_and_unload() if cfg.model.lora else module.model
                sd = m.state_dict()
        elif name == "fsdp":
            strat = trainer.strategy
            previous = strat._state_dict_type             # checkpoints are sharded; export needs the full dict
            strat._state_dict_type = "full"
            try:
                sd = _strip(strat.lightning_module_state_dict())    # collective; populated on rank 0
            finally:
                strat._state_dict_type = previous
        else:                                             # deepspeed: consolidate the checkpoint we just saved
            if trainer.is_global_zero:
                sd = _load_ckpt_state(final_ckpt)
        if trainer.is_global_zero:
            write_hf(sd, cfg, out_dir)
            print(f"[dapt] HF checkpoint written to {out_dir}")
        trainer.strategy.barrier("dapt_export")
        return Path(out_dir)
    except Exception as e:  # noqa: BLE001
        if trainer.is_global_zero:
            print(f"[dapt] HF export FAILED ({type(e).__name__}: {e}).\n"
                  f"       Training state is safe in {final_ckpt}. Export it later with:\n"
                  f"       python scripts/export_hf.py experiment=... ckpt_path={final_ckpt} export_dir={out_dir}")
        return None
