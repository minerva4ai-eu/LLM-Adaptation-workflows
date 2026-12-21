"""HOW the training is distributed. One config key (`trainer.strategy`) picks it; nothing else in the code changes.

  single     1 process, 1 device                     tiny models, debugging
  ddp        full replica per GPU, grads all-reduced  models that fit on one GPU (incl. LoRA)
  fsdp       params/grads/optimizer sharded (PyTorch) 7B-70B; `hybrid` = shard inside a node, replicate across nodes
  deepspeed  ZeRO stage 2/3 (+ CPU offload)           largest models / limited GPU memory

`plan_trainer` is pure Python (testable without torch) and returns a plain dict; `build_strategy` turns it into a
Lightning strategy object. Multi-node: launch with `srun` (1 task per GPU) or `torchrun`; Lightning reads the cluster
environment itself, `trainer.num_nodes` / `trainer.devices` must match the allocation.
"""
import os

STRATEGIES = ("single", "ddp", "fsdp", "deepspeed")
SHARDING = {"full": "FULL_SHARD", "grad_op": "SHARD_GRAD_OP", "hybrid": "HYBRID_SHARD", "none": "NO_SHARD"}


def devices_per_node(cfg) -> int:
    t = cfg.trainer
    if isinstance(t.devices, int):
        return t.devices
    for var in ("SLURM_NTASKS_PER_NODE", "LOCAL_WORLD_SIZE"):
        if os.environ.get(var):
            return int(os.environ[var].split("(")[0])
    raise ValueError("trainer.devices='auto' but the number of GPUs per node cannot be inferred; set it explicitly")


def world_size(cfg) -> int:
    if cfg.trainer.strategy == "single":
        return 1
    for var in ("WORLD_SIZE", "SLURM_NTASKS"):          # set by torchrun / srun for every process
        if os.environ.get(var):
            return int(os.environ[var])
    return devices_per_node(cfg) * int(cfg.trainer.num_nodes)


def plan_steps(n_blocks: int, micro_bs: int, accum: int, ws: int, epochs: float, max_steps: int):
    """(optimizer steps per epoch, total optimizer steps). The loader uses drop_last, like the real run."""
    per_epoch = n_blocks // (micro_bs * ws) // accum
    if per_epoch < 1:
        raise ValueError(f"{n_blocks} blocks < micro_batch({micro_bs}) x world({ws}) x accum({accum}): "
                         "the dataset is too small for this batch configuration")
    return per_epoch, (int(max_steps) if max_steps > 0 else max(1, int(per_epoch * epochs)))


def plan_trainer(cfg) -> dict:
    t, m = cfg.trainer, cfg.model
    name = t.strategy
    if name not in STRATEGIES:
        raise ValueError(f"trainer.strategy must be one of {STRATEGIES}, got {name!r}")
    ws, notes = world_size(cfg), []
    spec = dict(strategy=name, accelerator=t.accelerator, precision=t.precision, world_size=ws, notes=notes,
                devices=1 if name == "single" else t.devices, num_nodes=1 if name == "single" else int(t.num_nodes),
                timeout_minutes=int(t.timeout_minutes), kwargs={})
    if name != "single" and isinstance(t.devices, int) and ws != t.devices * int(t.num_nodes):
        notes.append(f"launcher world size ({ws}) != trainer.devices x num_nodes ({t.devices} x {t.num_nodes}); "
                     "Lightning will follow the launcher: fix the config or the allocation")
    if m.lora and name in ("fsdp", "deepspeed"):
        raise ValueError("LoRA is supported with strategy=single|ddp only (sharded export of adapters is not implemented)")
    if t.precision == "bf16-true":
        notes.append("bf16-true: weights AND optimizer updates are bf16; small learning rates (<=1e-5) can stall. "
                     "Prefer bf16-mixed for full-parameter continued pretraining.")
    if name == "fsdp":
        f = t.fsdp
        if f.sharding not in SHARDING:
            raise ValueError(f"trainer.fsdp.sharding must be one of {tuple(SHARDING)}")
        kw = dict(sharding_strategy=SHARDING[f.sharding], cpu_offload=bool(f.cpu_offload), state_dict_type=f.state_dict,
                  activation_checkpointing=bool(f.activation_checkpointing),
                  wrap_classes=list(f.wrap_classes) if f.wrap_classes else None)
        if f.sharding == "hybrid":
            if int(t.num_nodes) > 1:
                kw["device_mesh"] = (int(t.num_nodes), devices_per_node(cfg))   # (replicate across nodes, shard within)
            else:
                notes.append("hybrid sharding on 1 node is plain full sharding")
        if t.precision == "bf16-mixed" and m.dtype != "float32":
            notes.append("FSDP + bf16-mixed keeps parameters in the dtype they are loaded in: set model.dtype=float32 "
                         "so the sharded master weights stay fp32 (bf16 master weights lose small updates).")
        spec["kwargs"] = kw
    elif name == "deepspeed":
        d = t.deepspeed
        spec["kwargs"] = dict(stage=int(d.stage), offload_optimizer=bool(d.offload_optimizer),
                              offload_parameters=bool(d.offload_params), overlap_comm=True, contiguous_gradients=True)
        if int(d.stage) not in (2, 3):
            raise ValueError("trainer.deepspeed.stage must be 2 or 3")
        if d.offload_params and int(d.stage) != 3:
            raise ValueError("parameter offload needs ZeRO stage 3")
    return spec


def resolve_wrap_classes(cfg, explicit=None):
    """Transformer-block classes FSDP wraps/checkpoints. Auto: HF `_no_split_modules` read from a meta-device model."""
    import importlib
    if explicit:
        out = set()
        for path in explicit:
            mod, _, cls = path.rpartition(".")
            out.add(getattr(importlib.import_module(mod), cls))
        return out
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    conf = AutoConfig.from_pretrained(cfg.model.name_or_path, trust_remote_code=cfg.model.trust_remote_code)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(conf, trust_remote_code=cfg.model.trust_remote_code)
    names = set(getattr(m, "_no_split_modules", None) or [])
    classes = {type(x) for x in m.modules() if type(x).__name__ in names}
    if not classes:
        raise ValueError("cannot infer FSDP wrap classes; set trainer.fsdp.wrap_classes=[module.path.DecoderLayer]")
    return classes


def build_strategy(spec: dict, cfg):
    """Spec -> Lightning strategy object (imports Lightning lazily)."""
    from datetime import timedelta
    name, kw = spec["strategy"], dict(spec["kwargs"])
    timeout = timedelta(minutes=spec["timeout_minutes"])
    if name == "single":
        return "auto"
    import lightning.pytorch.strategies as S
    if name == "ddp":
        return S.DDPStrategy(timeout=timeout)
    if name == "fsdp":
        classes = resolve_wrap_classes(cfg, kw.pop("wrap_classes"))
        ac = kw.pop("activation_checkpointing")
        return S.FSDPStrategy(auto_wrap_policy=classes, activation_checkpointing_policy=classes if ac else None,
                              timeout=timeout, **kw)
    return S.DeepSpeedStrategy(timeout=timeout, **kw)
