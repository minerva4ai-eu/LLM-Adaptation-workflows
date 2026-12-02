"""LightningModule for RAFT fine-tuning with optional LoRA (or full fine-tuning)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import lightning as L
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

class RAFTLightningModel(L.LightningModule):
    def __init__(
        self,
        model_id: str,
        torch_dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        lora_enabled: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list[str]] = None,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        lr_scheduler: str = "cosine",
        num_training_steps: int = 0, 
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model_id = model_id
        self.torch_dtype_str = torch_dtype
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.lora_enabled = lora_enabled
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.lr_scheduler_type = lr_scheduler
        self.num_training_steps = num_training_steps
        self._model_configured = False

        if not self.lora_enabled and (self.load_in_4bit or self.load_in_8bit):
            raise ValueError(
                "lora_enabled=False (full fine-tuning) is incompatible with "
                "load_in_4bit/load_in_8bit. Full fine-tuning needs the base "
                "weights in a real trainable dtype (bf16/fp16/fp32) — set "
                "load_in_4bit: false and load_in_8bit: false in your model "
                "config, or re-enable lora_enabled for QLoRA."
            )

    # ── Model construction (sharded-context safe) ───────────────────────────

    def configure_model(self):
        """
        Called by Lightning at the correct point for sharded strategies
        (DeepSpeed ZeRO-3, FSDP) to intercept parameter creation. May be
        called more than once by Lightning in some resume/eval paths —
        guarded to run only once.
        """
        if self._model_configured:
            return
        self._model_configured = True

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(self.torch_dtype_str, torch.bfloat16)

        model_kwargs: dict = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
            "attn_implementation": (
                "sdpa" if os.environ.get("RAFT_STRICT_SDPA") == "1" else "flash_attention_2"
            ),
        }
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.load_in_8bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        _t = self._trainer
        print(
            f"[configure_model] rank={_t.global_rank if _t is not None else '?'} "
            f"loading {self.model_id} (dtype={self.torch_dtype_str}, "
            f"4bit={self.load_in_4bit}, 8bit={self.load_in_8bit}, "
            f"mode={'LoRA' if self.lora_enabled else 'full fine-tune'})"
        )
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)

        if self.lora_enabled:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

            if self.load_in_4bit or self.load_in_8bit:
                self.model = prepare_model_for_kbit_training(
                    self.model, use_gradient_checkpointing=True
                )

            target_modules = self.lora_target_modules or [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        else:
            for p in self.model.parameters():
                p.requires_grad_(True)

            n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in self.model.parameters())
            print(
                f"[configure_model] full fine-tuning: "
                f"{n_trainable:,}/{n_total:,} parameters trainable "
                f"({100 * n_trainable / n_total:.1f}%)"
            )

        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.enable_input_require_grads()


    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, input_ids, attention_mask, labels=None):
        if labels is None:
            return self.model(input_ids=input_ids, attention_mask=attention_mask)
        first_valid = (labels != -100).int().argmax(dim=-1)
        start = max(int(first_valid.min().item()) - 1, 0)

        T = input_ids.shape[1]
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=torch.arange(start, T, device=input_ids.device),
        )
        logits = out.logits[:, :-1].float()
        tgt = labels[:, start + 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=-100,
        )
        return CausalLMOutputWithPast(loss=loss)

    # ── Steps ────────────────────────────────────────────────────────────

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        labels = batch["labels"]

        valid_label_counts = (labels != -100).sum(dim=-1)
        n_fully_masked = (valid_label_counts == 0).sum().item()

        if n_fully_masked > 0:
            seq_lens = batch["attention_mask"].sum(dim=-1).tolist()
            raise ValueError(
                f"[{stage}] {n_fully_masked}/{labels.shape[0]} example(s) in this "
                f"batch have ZERO unmasked label tokens (all -100). This produces "
                f"NaN loss (0/0 in the cross-entropy mean) and will permanently "
                f"corrupt training on the next optimizer step under DDP. Sequence "
                f"lengths in this batch: {seq_lens}."
            )

        outputs: CausalLMOutputWithPast = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
        )
        loss = outputs.loss

        if not torch.isfinite(loss):
            valid_counts_str = valid_label_counts.tolist()
            raise ValueError(
                f"[{stage}] Non-finite loss ({loss.item()}) despite no fully-masked "
                f"examples in this batch (valid label token counts: "
                f"{valid_counts_str})."
            )

        ppl = torch.exp(loss.detach())
        self.log(f"{stage}/loss", loss, prog_bar=True, sync_dist=True)
        self.log(f"{stage}/ppl", ppl, prog_bar=False, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    # ── Optimiser ────────────────────────────────────────────────────────

    def configure_optimizers(self):
        no_decay = ["bias", "layer_norm.weight", "layernorm.weight"]

        decay_params = [
            p for n, p in self.model.named_parameters()
            if not any(nd in n for nd in no_decay) and p.requires_grad
        ]
        no_decay_params = [
            p for n, p in self.model.named_parameters()
            if any(nd in n for nd in no_decay) and p.requires_grad
        ]

        param_groups = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": self.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

        if not param_groups:
            raise ValueError(
                "No trainable parameters found in configure_optimizers(). "
                "configure_model() may not have run before this was called, "
                "or lora_target_modules doesn't match real module names."
            )

        print(
            f"[DEBUG] optimizer param groups: "
            f"{len(decay_params)} decay params, {len(no_decay_params)} no-decay params "
            f"-> {len(param_groups)} param group(s) built"
        )

        optimizer = torch.optim.AdamW(param_groups, lr=self.learning_rate)
        total_steps = int(self.trainer.estimated_stepping_batches)
        num_warmup = max(1, int(self.warmup_ratio * total_steps))
        print(f"[configure_optimizers] total optimizer steps={total_steps}, warmup={num_warmup}")
        scheduler = get_scheduler(
            self.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=num_warmup,
            num_training_steps=total_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    # ── Save ─────────────────────────────────────────────────────────────

    def save_pretrained(self, output_dir: str):
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        if self.lora_enabled:
            try:
                merged = self.model.merge_and_unload()
                merged.save_pretrained(output_dir)
                print(f"Merged LoRA model saved to {output_dir}")
            except Exception as e:
                print(f"Could not merge LoRA adapter: {e}. Saving adapter only.")
                self.model.save_pretrained(output_dir)
        else:
            self.model.save_pretrained(output_dir)
            print(f"Full fine-tuned model saved to {output_dir}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        tokenizer.save_pretrained(output_dir)