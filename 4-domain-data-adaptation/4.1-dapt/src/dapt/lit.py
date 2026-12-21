"""Lightning pieces: the module (HF causal LM), the data module (packed blocks) and the Trainer factory."""
import math
from pathlib import Path

import lightning.pytorch as pl
import torch
torch.backends.cuda.preferred_blas_library("cublas")
from torch.utils.data import DataLoader

from .data import PackedDataset
from .utils import get_dtype
from .dropcache import DropCache
import os



def lr_at(step: int, total: int, t) -> float:
    warm = max(1, int(total * t.warmup_ratio))
    if step < warm:
        return t.lr * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    floor = t.lr * t.min_lr_ratio
    return floor + 0.5 * (t.lr - floor) * (1 + math.cos(math.pi * prog))


def load_hf_model(m, hf_gradient_checkpointing: bool, device=None):
    from transformers import AutoModelForCausalLM
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3
    # must run before the model is instantiated
    apply_liger_kernel_to_qwen3(rope=False, rms_norm=False, swiglu=False,
                                cross_entropy=False, fused_linear_cross_entropy=True)
    kw = dict(dtype=get_dtype(m.dtype), trust_remote_code=m.trust_remote_code, low_cpu_mem_usage=True)
    if device is not None:
        kw["device_map"] = {"": device}
    model = AutoModelForCausalLM.from_pretrained(m.name_or_path, **kw)
    if hf_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    if m.lora:
        from peft import LoraConfig, get_peft_model
        tm = m.lora_target_modules
        model = get_peft_model(model, LoraConfig(r=m.lora_r, lora_alpha=m.lora_alpha, lora_dropout=m.lora_dropout,
                                                 target_modules=tm if isinstance(tm, str) else list(tm),
                                                 task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    return model


def _no_decay(name: str) -> bool:
    # by NAME, not ndim: under FSDP (use_orig_params) sharded matrices are 1-D views
    n = name.lower()
    return n.endswith(".bias") or "norm" in n


class DaptModule(pl.LightningModule):
    def __init__(self, cfg, total_steps: int, val_names: list, hf_gradient_checkpointing: bool, plan: dict):
        super().__init__()
        self.cfg, self.total_steps, self.val_names = cfg, total_steps, val_names
        self.hf_gc, self.plan = hf_gradient_checkpointing, plan
        self.model = None

    def on_train_start(self):
        import gc
        self.model.train()                      # HF loads in eval mode -> gradient checkpointing would be disabled
        gc.collect()
        torch.cuda.empty_cache()                # release the pre-shard full copy left in the cache
        print(f"[rank {self.trainer.global_rank}] after wrap: alloc={torch.cuda.memory_allocated()/2**30:.1f} GiB "
            f"reserved={torch.cuda.memory_reserved()/2**30:.1f} GiB", flush=True)

    def configure_model(self):
        if self.model is None:
            import torch.distributed as dist
            from .train import mem
            # dev = torch.device("cuda", self.trainer.local_rank) if torch.cuda.is_available() else None
            dev = self.trainer.strategy.root_device 
            lr, waves = self.trainer.local_rank, 4                  # 8 GCDs/node -> 2 ranks per wave
            for wave in range(waves):
                if lr % waves == wave:
                    mem(f"before load (wave {wave})")
                    self.model = load_hf_model(self.cfg.model, self.hf_gc, dev)
                    self.n_params = sum(p.numel() for p in self.model.parameters())
                    mem(f"after load (wave {wave})")
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
            p = next(self.model.parameters())
            print(f"[rank {self.trainer.global_rank}] dtype={p.dtype} device={p.device} "
                f"gpu_alloc={torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

            print(f"[rank {self.trainer.global_rank}] local_rank={self.trainer.local_rank} "
            f"cur_dev={torch.cuda.current_device()} n_vis={torch.cuda.device_count()} "
            f"HIP_VISIBLE={os.environ.get('HIP_VISIBLE_DEVICES')} ROCR={os.environ.get('ROCR_VISIBLE_DEVICES')} "
            f"gpu_alloc={torch.cuda.memory_allocated()/2**30:.1f} dtype={p.dtype} device={p.device}", flush=True)

    def training_step(self, batch, batch_idx):
        loss = self.model(input_ids=batch["input_ids"], labels=batch["labels"], use_cache=False).loss
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        loss = self.model(input_ids=batch["input_ids"], labels=batch["labels"], use_cache=False).loss
        self.log(f"val/{self.val_names[dataloader_idx]}_loss", loss, on_epoch=True, sync_dist=True,
                 add_dataloader_idx=False, batch_size=batch["input_ids"].shape[0])
    
    def on_validation_start(self):
        self.zero_grad(set_to_none=True)        # free grads before eval
        torch.cuda.empty_cache()

    def on_validation_epoch_end(self):
        for n in self.val_names:                      # val/replay_ppl must NOT rise: forgetting monitor
            loss = self.trainer.callback_metrics.get(f"val/{n}_loss")
            if loss is not None:
                self.log(f"val/{n}_ppl", torch.exp(loss))

    def configure_optimizers(self):
        t = self.cfg.train
        decay, plain = [], []
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                (plain if _no_decay(n) else decay).append(p)
        groups = [{"params": decay, "weight_decay": t.weight_decay}, {"params": plain, "weight_decay": 0.0}]
        if self.plan["strategy"] == "deepspeed" and self.plan["kwargs"].get("offload_optimizer"):
            from deepspeed.ops.adam import DeepSpeedCPUAdam      # ZeRO-offload needs the CPU Adam
            opt = DeepSpeedCPUAdam(groups, lr=t.lr, betas=(t.beta1, t.beta2), eps=t.eps, adamw_mode=True)
        else:
            opt = torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2), eps=t.eps, fused=bool(t.fused_adamw))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, self.total_steps, t) / t.lr)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if gradient_clip_val is None:
            return
        strat = self.trainer.strategy
        fsdp_model = getattr(strat, "model", None)
        if self.plan["strategy"] == "fsdp" and hasattr(fsdp_model, "clip_grad_norm_"):
            # FSDP-aware: the norm is all-reduced across shards (a plain torch clip would use only the local shard)
            norm = fsdp_model.clip_grad_norm_(gradient_clip_val)
            self.log("train/grad_norm", norm, on_step=True, on_epoch=False)
        else:
            self.clip_gradients(optimizer, gradient_clip_val=gradient_clip_val,
                                gradient_clip_algorithm=gradient_clip_algorithm or "norm")

class PackedDataModule(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        proc = Path(cfg.data.output_dir)
        self.train_ds = PackedDataset(proc / "train.npy")
        self.val = {r: PackedDataset(proc / f"val_{r}.npy") for r in ("domain", "replay")
                    if (proc / f"val_{r}.npy").exists()}

    def _loader(self, ds, train: bool):
        t = self.cfg.train
        nw = int(t.num_workers) if train else 0   # no workers for validation
        return DataLoader(ds, batch_size=t.micro_batch_size, shuffle=train, drop_last=train, num_workers=nw,
                          pin_memory=True, persistent_workers=nw > 0)

    def train_dataloader(self):                       # Lightning adds the DistributedSampler itself
        return self._loader(self.train_ds, True)

    def val_dataloader(self):
        return [self._loader(ds, False) for ds in self.val.values()]


def build_trainer(cfg, plan: dict, strategy, total_steps: int, has_val: bool, out: Path) -> pl.Trainer:
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    t = cfg.train
    callbacks = [LearningRateMonitor(logging_interval="step"),
                 # rolling checkpoint: full state (to resume) but only the latest one is kept
                 ModelCheckpoint(dirpath=out / "checkpoints", filename="step-{step}", auto_insert_metric_name=False,
                                 every_n_train_steps=int(t.save_every), save_top_k=1, save_on_train_epoch_end=False),
                 ThroughputMonitor(seq_len=int(cfg.data.seq_len), micro_bs=int(t.micro_batch_size),
                               accum=int(t.grad_accum_steps)),
                 DropCache(cfg)]
    if int(t.milestone_every) > 0:                    # permanent, weights-only
        callbacks.append(ModelCheckpoint(dirpath=out / "milestones", filename="step-{step}", auto_insert_metric_name=False,
                                         every_n_train_steps=int(t.milestone_every), save_top_k=-1,
                                         save_weights_only=True, save_on_train_epoch_end=False))
    logger = False
    if t.logger == "csv":
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(out), name="logs")
    elif t.logger == "wandb":
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(project=t.wandb_project, save_dir=str(out))
    kw = dict(val_check_interval=int(t.eval_every) * int(t.grad_accum_steps), check_val_every_n_epoch=None,
              limit_val_batches=1.0) if has_val else dict(limit_val_batches=0)
    return pl.Trainer(accelerator=plan["accelerator"], devices=plan["devices"], num_nodes=plan["num_nodes"],
                      strategy=strategy, precision=plan["precision"], max_steps=total_steps, max_epochs=-1,
                      accumulate_grad_batches=int(t.grad_accum_steps), gradient_clip_val=float(t.max_grad_norm),
                      gradient_clip_algorithm="norm", num_sanity_val_steps=0, log_every_n_steps=int(t.log_every),
                      callbacks=callbacks, logger=logger, default_root_dir=str(out), **kw)


import time
from lightning.pytorch.callbacks import Callback

class ThroughputMonitor(Callback):
    """tokens/s, TFLOPs/GPU and MFU per optimizer step."""
    def __init__(self, seq_len, micro_bs, accum, peak_tflops=980.0, skip=2):
        self.seq_len, self.micro_bs, self.accum = seq_len, micro_bs, accum
        self.peak, self.skip = peak_tflops, skip     # MI300A bf16 dense ~980 TFLOPs: check your spec
        self.t0, self.n_params, self.attn_per_tok, self.ckpt_factor = None, None, None, 1.0

    def on_train_start(self, trainer, pl_module):
        # count BEFORE sharding matters: under FSDP p.numel() is the local shard, so read the config instead
        c = pl_module.model.config
        self.n_params = pl_module.n_params                       # set in configure_model, see below
        # attention term (PaLM): 12 * L * (heads*head_dim) * T per token, fwd+bwd
        hd = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        self.attn_per_tok = 12 * c.num_hidden_layers * c.num_attention_heads * hd * self.seq_len
        torch.cuda.synchronize(); self.t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % self.accum != 0:
            return
        torch.cuda.synchronize()
        now = time.perf_counter(); dt = now - self.t0; self.t0 = now
        if trainer.global_step < self.skip:                      # ignore warm-up/compile steps
            return
        world = trainer.world_size
        tok_step = self.micro_bs * self.accum * world * self.seq_len
        flops_tok = 6 * self.n_params + self.attn_per_tok        # model FLOPs (MFU convention)
        tflops_gpu = flops_tok * tok_step / dt / world / 1e12
        pl_module.log_dict({
            "perf/step_time_s": dt,
            "perf/tokens_per_s": tok_step / dt,
            "perf/tokens_per_s_per_gpu": tok_step / dt / world,
            "perf/tflops_per_gpu": tflops_gpu,
            "perf/mfu": tflops_gpu / self.peak,
            "perf/max_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
        }, on_step=True, on_epoch=False, rank_zero_only=True)