# QLoRA: Quantized Low-Rank Adaptation Fine-Tuning on medical ChatDoctor data

Fine-tuning an LLM with QLoRA (Quantized Low-Rank Adaptation) on the medical Q&A dataset `lavita/ChatDoctor-HealthCareMagic-100k` using a step-by-step guided Jupyter Notebook.

## Repository layout

```
.
├── configs/                  # Configs to fine-tune a model (hyperparamters, etc.)
├── qlora-finetuning.ipynb     # Step-by-step Jupyter notebook with explanations
└── utils
    ├── config.py             # Handle configuration files (configs/, .env)
    ├── eval.py               # Functions to compare model generations (quality + perplexity)
    ├── generation.py         # Functions to generate contents with a model
    ├── gpu.py                # Helper functions for hardware related content
```

## 0. Initialize the uv environment

```sh
./install.sh cuda .venv  # Usage: ./install.sh [rocm|cuda] [env_dir] [--hpc] [--cache-dir <dir>]
```

For headless HPC clusters without a Jupyter interface, add `--hpc` to install `nbconvert`:

```sh
./install.sh cuda .venv --hpc
```

**Options & Environment Variables:**
- `[rocm|cuda]`: GPU backend to install (default: `cuda`).
- `[env_dir]`: Target virtual environment path (default: `.venv`).
- `--hpc` (or `HPC=1`): Installs the `hpc` extra (`nbconvert`) to run notebooks headlessly via CLI or `sbatch`.
- `--cache-dir <dir>` (or `UV_CACHE_DIR`): Overrides the `uv` cache path. When `$SCRATCH` is set on a cluster, the cache automatically defaults to `$SCRATCH/.cache/uv` to avoid saturating small `$HOME` quotas.


## 1. Data & model prerequisites

Both the dataset and the base model must be downloaded before training (on HPC, to this on a node with internet access and keep the copies on personal or shared storage (prioritize $SCRATCH), since compute nodes may not reach the hub). Depending on the HPC system, the dataset and the base model may be available in a shared storage (please check with HPC system's support or consult its documentation).

- **Dataset**: [lavita/ChatDoctor-HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k)

```sh
hf download lavita/ChatDoctor-HealthCareMagic-100k \
   --repo-type dataset \
   --local-dir data/ChatDoctor-HealthCareMagic-100k
```

The script loads the parquet files from the download's `data/` subdirectory, make sure `DATA_DIR` in `.env` points to `data/` (or wherever you keep the copy).

- **Base model**: `google/gemma-4-12B-it`, `google/gemma-4-E4B-it` have configuration files and are supported.

```sh
HF_TOKEN=<your-hf-token> hf download <repo/your-base-model> \
   --local-dir models/<your-base-model
```

Point `MODELS_DIR` in `.env` at the local copy. 

- **Output**: `OUTPUT_DIR` in .env` is where the checkpoints and the final model are written.

You must rename `.env.example` into `.env` and update it with your variables before running scripts and notebooks.


## 2. Interactive notebook

Depending on which HPC system you are using (Mare Nostrum 5, Jean-Zay, etc.), follow the specific instructions for running a Jupyter Notebook or run it with nbconvert (--hpc venv extra). Once everything is set up, you can follow the step-by-step notebook **`qlora-finetuning.ipynb`**, complete with explanations, to fine-tune an LLM using QLoRA, and explore the configuration files or utils files for more information and to conduct further experiments.

The Jupyter notebook `qlora-finetuning.ipynb` contains:
- an overview of LoRA with technical details
- data preparation
- model fine-tuning, including explanations, ranging from model instantiation to saving the adapter
- a comparative inference analysis between the base model and the fine-tuned model
- an explanatory conclusion


## Notes

- Ensure the HPC resources (SLURM account/QOS) are available before execution. The data, models, and other information may need to be adapted to your specific use case and situation. 
- `uv sync` must be (re)run wherever `uv` is available after changing the `pyproject.toml`.


## Contact 

For further assistance or question, reach out to info@minerva4ai.eu or open an Issue on this repo.
