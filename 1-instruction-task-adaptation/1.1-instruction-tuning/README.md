# Instruction tuning: full fine-tuning of Gemma-2-2B-it on medical ChatDoctor data

Full fine-tuning of `google/gemma-2-2b-it` on the medical Q&A dataset
`lavita/ChatDoctor-HealthCareMagic-100k`, driven by **yaml-hydra configs** — the
script-based equivalent of the interactive Jupyter demo.

The trained model will:
- Use professional, clinical language
- Provide structured and cautious responses
- Mimic doctor-like communication

```
data/ChatDoctor-HealthCareMagic-100k/          (local parquet copy)
   -> src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py   (yaml-hydra configs/)
   -> FULL_FT_MODEL_PATH            (checkpoints + final model, default models/full_model_chatdoctor_gemma-2-2b-it)
```

## Repository layout

```
.
├── src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py   # Hydra entry point (SFTTrainer, full FT)
├── configs/                                        # Hydra configs
│   ├── config.yaml                                # defaults + project + inference + hydra.run.dir
│   ├── model/gemma-2-2b.yaml                      # base model (HF id or local path via .env)
│   ├── training/default.yaml                      # full-FT hyper-parameters (HF Trainer keys)
│   └── data/chatdoctor.yaml                       # dataset path, split, workshop subsample
├── notebooks/
│   ├── demo-jupyter-notebook-AddKnowledgeToLLMs-Medical-Data-FullFT.ipynb   # interactive demo (reads .env)
│   └── utils/utils.py                             # get_gpu_memory(), generate_chat_response(), ...
├── examples/marenostrum5/                         # MareNostrum 5-specific launchers
│   ├── launch_train.sbatch                        # SLURM training launch (1 node x 1 GPU)
│   ├── submit_initialize_jupyter_notebook.sh      # SLURM job: start Jupyter server on a GPU node
│   └── connect_to_jupyter_notebook.sh             # local PC: double SSH tunnel to the server
├── .env                                           # DATA_PATH / MODEL_PATH / FULL_FT_MODEL_PATH
├── data/                                          # ChatDoctor-HealthCareMagic-100k (downloaded here, git-ignored)
└── models/                                        # base model + trained models (git-ignored)
```

## 0. Initialize the uv environment

```bash
./install.sh cuda .venv      # usage: ./install.sh [rocm|cuda] [env_dir]
source .venv/bin/activate
```

## 1. Data & model prerequisites

Both the dataset and the base model must be downloaded before training (on HPC, do this on a
node with internet access and keep the copies on shared storage, since compute nodes may not
reach the hub).

- **Dataset**: [`lavita/ChatDoctor-HealthCareMagic-100k`](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k)

  ```bash
  huggingface-cli download lavita/ChatDoctor-HealthCareMagic-100k --repo-type dataset \
      --local-dir data/ChatDoctor-HealthCareMagic-100k
  ```

  The script loads the parquet files from the download's `data/` subdirectory — make sure
  `DATA_PATH` in `.env` points to `data/ChatDoctor-HealthCareMagic-100k/data` (or wherever you
  keep the copy).

- **Base model**: [`google/gemma-2-2b-it`](https://huggingface.co/google/gemma-2-2b-it) — a
  *gated* model, so accept the license on the Hugging Face page first, then download with your
  HF token:

  ```bash
  HF_TOKEN=<your-hf-token> huggingface-cli download google/gemma-2-2b-it \
      --local-dir models/gemma-2-2b-it
  ```

  Point `MODEL_PATH` in `.env` at the local copy. Leave it empty instead to let the script
  pull the model from the HF hub at runtime (this also needs `HF_TOKEN` set).

- **Output**: `FULL_FT_MODEL_PATH` in `.env` is where checkpoints + the final model are written.
  Unset → `outputs/<run_name>` instead.

`.env` lives at the project root (not under `examples/`) because it is the single source of
truth shared by the notebook, the training script and the SLURM launcher.

## 2. Train

Config is composed by Hydra (`configs/config.yaml`: `model`, `training`, `data`).

```bash
# from the 1.1-instruction-tuning/ root
python src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py          # defaults
python src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py \
    data.train_subset=500 training.num_train_epochs=1                            # overrides
sbatch examples/marenostrum5/launch_train.sbatch                                # 1 node x 1 GPU
```

Minimal smoke run (~5 min, 1 GPU; writes only under `outputs/`):

```bash
FULL_FT_MODEL_PATH=outputs/smoke_chatdoctor_full_ft \
python src/demo-python-script-AddKnowledgeToLLMs-Medical-Data-FullFT.py \
    data.train_subset=64 data.val_subset=16 training.num_train_epochs=1 \
    training.gradient_accumulation_steps=1 training.logging_steps=5 \
    training.eval_strategy=no training.save_strategy=no inference.max_new_tokens=32
```

Config keys read by the code:

| section | keys |
|---|---|
| `model` | `name`, `model_id`, `local_model_path`, `max_length`, `torch_dtype`, `device_map` |
| `training` | `per_device_train_batch_size`, `gradient_accumulation_steps`, `num_train_epochs`, `learning_rate`, `fp16`, `bf16`, `logging_strategy`, `logging_steps`, `warmup_steps`, `eval_strategy`, `eval_steps`, `save_strategy`, `save_total_limit`, `report_to`, `remove_unused_columns` |
| `data` | `train_path`, `val_split`, `train_subset`, `val_subset`, `num_proc` |
| `inference` | `max_new_tokens`, `temperature`, `top_p`, `top_k`, `no_repeat_ngram_size` |

After training, the script saves the model to `project.output_dir` and runs a side-by-side
inference comparison (base model vs full-FT model) on a medical Q&A prompt.

## 3. Interactive notebook

The Jupyter demo does the same steps cell by cell. It reads the same repo-root `.env`
automatically (`dotenv.find_dotenv()`), so no path editing is needed.

Both launcher scripts are machine-specific (BSC's MareNostrum 5: login node, compute node,
account and the workshop conda environment are hard-coded) — adjust them for other machines.

1. **Start the Jupyter server on an HPC compute node** (run on the login node, from the
   `1.1-instruction-tuning/` root):

   ```bash
   sbatch examples/marenostrum5/submit_initialize_jupyter_notebook.sh
   ```

2. **Get the access token** — Jupyter prints it in the job's error log
   (`logs/jupyter_server_<jobid>.err`):

   ```bash
   grep 'token=' logs/jupyter_server_<jobid>.err
   # ... ServerApp] http://127.0.0.1:8888/tree?token=<token>
   ```

3. **Connect from your local PC** (not from the HPC). From a local copy of this repo, the
   script sets up a double SSH tunnel (compute node → login node → your machine) exposing
   port 8888 locally:

   ```bash
   bash examples/marenostrum5/connect_to_jupyter_notebook.sh
   ```

   Then open `http://localhost:8888/tree?token=<token>` in your browser. Press ENTER twice in
   the tunnel script (or `Ctrl+C`) to stop the tunnels.

## Notes

- Ensure the HPC resources (SLURM account/QOS) are available before execution. The
  `examples/marenostrum5/` launchers are machine-specific — adapt them for other users or clusters.
- `uv sync` must be (re)run wherever `uv` is available after changing `pyproject.toml`, so the
  lock file picks up `hydra-core` / `omegaconf`.
- Hydra writes its config snapshot (`.hydra/`) next to the trained model, mirroring the
  pre-Hydra layout where checkpoints and the final model shared `FULL_FT_MODEL_PATH`.

## Contact

For further assistance, reach out to **info@minerva4ai.eu**.
