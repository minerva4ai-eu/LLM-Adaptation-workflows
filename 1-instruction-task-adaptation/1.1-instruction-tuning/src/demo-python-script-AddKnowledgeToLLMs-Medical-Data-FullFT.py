# =====================================================
# Instruction-Tuning - Full Fine-Tuning (Full FT)
# =====================================================
# Dataset: lavita/ChatDoctor-HealthCareMagic-100k
# HuggingFace: https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k
#
# Base Model: google/gemma-2-2b-it
# HuggingFace: https://huggingface.co/google/gemma-2-2b-it
#
# Python script equivalent of:
#   demo-jupyter-notebook-AddKnowledgeToLLMs-Medical-Data-FullFT.ipynb
#
# Hydra entry point — every hyper-parameter comes from configs/ (see configs/config.yaml).
#
# Run from the 1.1-instruction-tuning/ root:
#   python src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py
#
# Override any config key, e.g.:
#   python src/demo-...-FullFT.py data.train_subset=500 training.num_train_epochs=1
#   python src/demo-...-FullFT.py project.output_dir=outputs/my_run
#
# SLURM launch:
#   sbatch examples/marenostrum5/launch_train.sbatch
# =====================================================

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The utils/ package lives in src/ (shared with the Jupyter demo).
sys.path.insert(0, str(REPO_ROOT / "src"))

import dotenv

# Load the shared .env (DATA_PATH / MODEL_PATH / FULL_FT_MODEL_PATH) BEFORE Hydra
# composes the config, so ${oc.env:...} interpolations can resolve it.
dotenv.load_dotenv(REPO_ROOT / ".env")

import hydra
import torch
from datasets import load_dataset
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer
from utils.utils import generate_chat_response, get_gpu_memory


def resolve_model_path(cfg_model) -> str:
    """local_model_path (if set and existing) > model_id (HF hub fallback)."""
    local = cfg_model.get("local_model_path", None)
    if local:
        p = Path(local)
        if not p.exists():
            raise FileNotFoundError(
                f"local_model_path '{local}' does not exist. Check your .env / model config."
            )
        return str(p)
    return cfg_model.model_id


def _abs(base: Path, p) -> Path:
    """Re-anchor a possibly-relative config path to the launch directory.

    Hydra chdirs into hydra.run.dir before main() runs, so relative paths in the
    config must be resolved against the original working directory.
    """
    p = Path(p)
    return p if p.is_absolute() else base / p


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    # Hydra already chdir'ed into hydra.run.dir (= project.output_dir).
    # get_original_cwd() = launch directory, i.e. the old cfg.hydra.runtime.cwd
    # (the hydra node is no longer part of the job config in Hydra 1.3).
    base = Path(get_original_cwd())
    data_path = _abs(base, cfg.data.train_path)
    output_dir = _abs(base, cfg.project.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.project.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Check path where we want to store our Full Fine-tuned Model
    print(f"Full FT model output dir: {output_dir}")

    # Check GPUs available (equivalent of `!nvidia-smi` in the notebook)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi"])
    # Check GPU memory
    print("GPU memory:", get_gpu_memory())

    # =====================================================
    # 1. Load ChatDoctor Dataset
    # =====================================================
    # Load the dataset from the local directory
    chatdoctor = load_dataset(str(data_path))
    print(chatdoctor)

    # =====================================================
    # 2. Model Path & Tokenizer
    # =====================================================
    # Define the model we want to fine tune.
    model_path = resolve_model_path(cfg.model)

    # Get Model Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Model used for Full Fine-Tuning: {model_path}")

    # =====================================================
    # 3. Apply Chat Template & Data Collator with Dynamic Padding
    # =====================================================
    def format_chat_template(row):
        row_json = [
            {
                "role": "user",
                "content": f"INSTRUCTION:\n{row['instruction']}\n\nPATIENT MESSAGE:\n{row['input']}",
            },
            {"role": "assistant", "content": row["output"]},
        ]
        row["text"] = tokenizer.apply_chat_template(row_json, tokenize=False)
        return row

    # Apply chat template to all data
    chatdoctor = chatdoctor.map(format_chat_template, num_proc=cfg.data.num_proc)

    # Split Train and Test datasets
    split_dataset = chatdoctor["train"].train_test_split(
        test_size=cfg.data.val_split,
        seed=cfg.project.seed,
        shuffle=True,
    )
    train_dataset = split_dataset["train"]
    val_dataset = split_dataset["test"]

    # Define the Data Collator for creating batches of the data
    def data_collator(batch):
        tokenized = tokenizer(
            [example["text"] for example in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.model.max_length,
        )
        # For causal LM, labels are just input_ids
        tokenized["labels"] = tokenized["input_ids"].clone()
        return tokenized

    # Subsample for workshop (select only X rows)
    train_data = train_dataset.select(range(cfg.data.train_subset))
    val_data = val_dataset.select(range(cfg.data.val_subset))

    # =====================================================
    # 4. Read Model + Full Fine-Tuning
    # =====================================================
    # Read Base Model
    torch_dtype = getattr(torch, cfg.model.torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=cfg.model.device_map,
    )

    # Define Training Arguments (SFTConfig = TrainingArguments + trl extras).
    # skip_prepare_dataset: keep the data exactly as the custom collator prepares it
    # (no EOS append / re-tokenization by trl's default dataset prep).
    train_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        num_train_epochs=cfg.training.num_train_epochs,
        learning_rate=cfg.training.learning_rate,
        fp16=cfg.training.fp16,
        bf16=cfg.training.bf16,
        logging_strategy=cfg.training.logging_strategy,
        logging_steps=cfg.training.logging_steps,
        warmup_steps=cfg.training.warmup_steps,
        eval_strategy=cfg.training.eval_strategy,
        eval_steps=cfg.training.eval_steps,
        save_strategy=cfg.training.save_strategy,
        save_total_limit=cfg.training.save_total_limit,
        report_to=cfg.training.report_to,
        remove_unused_columns=cfg.training.remove_unused_columns,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    # Trainer class
    full_trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    # Before training
    torch.cuda.reset_peak_memory_stats()
    print("Allocated before training:", torch.cuda.memory_allocated() / 1e9, "GB")
    print("Reserved before training:", torch.cuda.memory_reserved() / 1e9, "GB")

    # Train Full Model with the Medical Q&A data.
    # After training, get peak memory usage
    full_trainer.train()

    print(
        "Peak Allocated during training:", torch.cuda.max_memory_allocated() / 1e9, "GB"
    )
    print(
        "Peak Reserved during training:", torch.cuda.max_memory_reserved() / 1e9, "GB"
    )

    # =====================================================
    #    4.1. Save Full Fine-Tuning Model
    # =====================================================
    # FT Full Model - ChatDoctor
    full_ft_model_chatdoctor = full_trainer.model

    # Save Full Model - ChatDoctor
    full_ft_model_chatdoctor.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # =====================================================
    # 5. Restart Kernel (script equivalent)
    # =====================================================
    # Restart Kernel to clear cached objects and training artifacts
    # and to free GPU Memory (VRAM). This ensures a clean state for inference
    # and prevent Out-Of-Memory (OOM) errors.
    import gc

    del full_trainer, model, full_ft_model_chatdoctor
    del train_dataset, val_dataset, train_data, val_data, split_dataset
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # =====================================================
    # 6. Inference with Base Model and Full FT Model
    # =====================================================
    # Define path where Full FT Model is saved.
    save_path_full_ft_model = str(output_dir)

    # Read Base Model and Base Tokenizer
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,  # Reduce GPU memory
        device_map=cfg.model.device_map,  # Automatically put layers on GPU
    )
    base_tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Read Full FT Model and Full FT Tokenizer
    full_model = AutoModelForCausalLM.from_pretrained(
        save_path_full_ft_model,
        torch_dtype=torch_dtype,  # Reduce GPU memory
        device_map=cfg.model.device_map,  # Automatically put layers on GPU
    )
    full_tokenizer = AutoTokenizer.from_pretrained(save_path_full_ft_model)

    instruction = "If you are a doctor, please answer the medical questions based on the patient's description."

    user_message = "I woke up this morning feeling the whole room is spinning when i was sitting down. I went to the bathroom walking unsteadily, as i tried to focus i feel nauseous. I try to vomit but it wont come out.. After taking panadol and sleep for few hours, i still feel the same.. By the way, if i lay down or sit down, my head do not spin, only when i want to move around then i feel the whole world is spinning.. And it is normal stomach discomfort at the same time? Earlier after i relieved myself, the spinning lessen so i am not sure whether its connected or coincidences.. Thank you doc!"

    messages = [
        {
            "role": "user",
            "content": f"INSTRUCTION:\n{instruction}\n\nPATIENT MESSAGE:\n{user_message}",
        }
    ]

    def _generate(model_, tokenizer_):
        return generate_chat_response(
            messages=messages,
            model=model_,
            tokenizer=tokenizer_,
            device="cuda",
            max_new_tokens=cfg.inference.max_new_tokens,
            temperature=cfg.inference.temperature,
            top_p=cfg.inference.top_p,
            top_k=cfg.inference.top_k,
            no_repeat_ngram_size=cfg.inference.no_repeat_ngram_size,
        )

    # =====================================================
    #    6.1. Inference with Base Model
    # =====================================================
    print("=== Base model response ===")
    print(_generate(base_model, base_tokenizer))

    # =====================================================
    #    6.2. Inference with Full FT Model
    # =====================================================
    print("=== Full FT model response ===")
    print(_generate(full_model, full_tokenizer))


if __name__ == "__main__":
    main()
