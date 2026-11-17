"""
Fine-tune Qwen3.5 2B / 9B on RAFT data using Lightning + Hydra.
Usage:
  # default model config
  python train.py

  # 9B
  python train.py model=qwen3_9b

  # Override any param
  python train.py model=qwen3_9b training.batch_size=2 training.max_epochs=5

  # Multi-GPU / multi-node (num_nodes must match the SLURM allocation)
  python train.py training.strategy=ddp training.devices=4 training.num_nodes=1
"""

import os
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
from pathlib import Path
import hydra
import lightning as L
import torch
torch.backends.cuda.preferred_blas_library("cublas")
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger, CSVLogger
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).parent))
from src.data_module import RAFTDataModule
from src.model import RAFTLightningModel

def resolve_model_path(cfg_model) -> str:
    """local_model_path (if set) > model_id (HF cache fallback)."""
    local = cfg_model.get("local_model_path", None)
    if local:
        p = Path(local)
        if not p.exists():
            raise FileNotFoundError(
                f"local_model_path '{local}' does not exist. "
                "Check your model config."
            )
        return str(p)
    return cfg_model.model_id


def get_logger(cfg: DictConfig, output_dir: str):
    """Return logger(s). Falls back to CSV if wandb not available."""
    loggers = [CSVLogger(save_dir=output_dir, name="csv_logs")]
    try:
        import wandb  # noqa: F401

        loggers.append(
            WandbLogger(
                project=cfg.project.name,
                name=cfg.project.run_name,
                save_dir=output_dir,
            )
        )
        print("WandB logger enabled.")
    except ImportError:
        print("wandb not installed — using CSV logger only.")
    return loggers


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    L.seed_everything(cfg.project.seed, workers=True)

    output_dir = cfg.project.output_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path(cfg.model)
    print(f"Model path: {model_path}")

    dm = RAFTDataModule(
        model_id=model_path,
        train_path=cfg.data.train_path,
        eval_path=cfg.data.eval_path,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
        max_length=cfg.model.max_length,
        enable_thinking=cfg.data.get("enable_thinking", False),
        val_split=cfg.data.get("val_split", 0.1),
        seed=cfg.project.seed,
        validate_limit=cfg.data.get("validate_limit", 2000),
    )

    lora_cfg = cfg.model.lora
    lit_model = RAFTLightningModel(
        model_id=model_path,
        torch_dtype=cfg.model.torch_dtype,
        load_in_4bit=cfg.model.load_in_4bit,
        load_in_8bit=cfg.model.load_in_8bit,
        lora_enabled=lora_cfg.enabled,
        lora_r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        lora_target_modules=list(lora_cfg.target_modules),
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_ratio=cfg.training.warmup_ratio,
        lr_scheduler=cfg.training.lr_scheduler,
    )

    ckpt_callback = ModelCheckpoint(
        dirpath=os.path.join(output_dir, "checkpoints"),
        filename="epoch{epoch:02d}-valloss{val/loss:.4f}",
        auto_insert_metric_name=False,
        monitor=cfg.training.monitor,
        mode=cfg.training.monitor_mode,
        save_top_k=cfg.training.save_top_k,
        save_last=True,
        verbose=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    early_stop = EarlyStopping(
        monitor=cfg.training.monitor,
        patience=5,
        mode=cfg.training.monitor_mode,
        verbose=True,
    )

    trainer = L.Trainer(
        max_epochs=cfg.training.max_epochs,
        precision=cfg.training.precision,
        devices=cfg.training.devices,
        num_nodes=cfg.training.get("num_nodes", 1),
        accelerator=cfg.training.accelerator,
        strategy=cfg.training.strategy,
        accumulate_grad_batches=cfg.training.gradient_accumulation_steps,
        gradient_clip_val=cfg.training.gradient_clip_val,
        val_check_interval=cfg.training.val_check_interval,
        log_every_n_steps=cfg.training.log_every_n_steps,
        callbacks=[ckpt_callback, lr_monitor, early_stop],
        logger=get_logger(cfg, output_dir),
        default_root_dir=output_dir,
    )

    print(f"[BACKEND]:{torch.backends.cuda.preferred_blas_library()}")
    trainer.fit(lit_model, datamodule=dm)

    if trainer.is_global_zero:
        best_path = ckpt_callback.best_model_path
        print(f"\nBest checkpoint: {best_path}")

        ckpt_file = best_path
        if str(cfg.training.strategy).startswith("deepspeed"):
            from lightning.pytorch.utilities.deepspeed import (
                convert_zero_checkpoint_to_fp32_state_dict,
            )

            ckpt_file = os.path.join(output_dir, "consolidated.ckpt")
            print(f"[rank 0] Consolidating ZeRO checkpoint {best_path} -> {ckpt_file} ...")
            convert_zero_checkpoint_to_fp32_state_dict(best_path, ckpt_file)

        best_model = RAFTLightningModel.load_from_checkpoint(ckpt_file, map_location="cpu")

        save_dir = os.path.join(output_dir, "best_model")
        best_model.save_pretrained(save_dir)
        print(f"Model saved to: {save_dir}")

        with open(os.path.join(output_dir, "model_id.txt"), "w") as f:
            f.write(model_path)

    trainer.strategy.barrier()


if __name__ == "__main__":
    main()