# README

## Overview
This notebook demonstrates how to fine-tune a language model using **QLoRA (Quantized Low-Rank Adaptation)**, a highly efficient extension of PEFT that combines **4-bit quantization** with **LoRA adapters**.

QLoRA enables training large models with very limited hardware by reducing memory usage while preserving strong performance. This makes it especially suitable for experimenting with medical datasets on consumer GPUs.

Notebook to focus on:
- Use professional, clinical language  
- Provide structured and cautious responses  
- Learn medical-style instruction-following behavior  
- Operate efficiently under constrained resources  

Key aspects covered:
- Loading a model in 4-bit precision  
- Applying LoRA adapters on top of a quantized model  
- Fine-tuning with a medical instruction dataset  
- Achieving a balance between performance, memory usage, and speed  

This approach is ideal for building scalable medical assistants when compute resources are limited, combining **efficiency, adaptability, and strong performance**.


## Files Explanation

### 1. `fine-tune-dev-jup-env.yaml`
This file contains the necessary dependencies required to set up the environment for Fine-Tuning models and creating RAGs and Agents. It includes packages related to:
- `Jupyter Notebook` for running example notebook
- `FAISS` for vector search
- `langchain` for creating Agents
- Other essential libraries for Fine-tuning, PEFT, inference and RAG implementation


### 2. `submit_initialize_jupyter_notebook.sh`
A SLURM script for requesting 1 node with 1 GPU to run all the jupyter notebooks (Full FT, LoRA FT, QLoRA FT, RAG and Agents) on **MareNostrum 5**. It includes:
- Loading needed modules
- Activate environment used (modify the path if needed)
- Add the kernel that we want to use in our jupyter notebook
- Run the jupyter notebook
It allow us to initialize Jupyter Notebook server on **Marenostrum 5**. This allows users to interact with the notebook remotely.


### 3. Notebooks/demo-jupyter-notebook-AddKnowledgeToLLMs-Medical-Data-QLoRA.ipynb
Jupyter Notebook script that allows us to FineTune using QLoRA the model `gemma-2-2b-it` using a Medical Dataset.

### 4. `connect_to_jupyter_notebook.sh`
A shell script to run locally that allow users to create the port forwarding from compute node to your local (Compute <--> Login <--> Local) in a safe way automatically.

### 5. notebooks/utils/
That folder contains a 'utils.py' Python script that contains some functions such as `get_gpu_memory()`, `generate_chat_response()`, `generate_RAG_response()`, `query_vllm()` and `query_vllm_stream()` that allow us to reuse them in the different jupyter notebooks.



## Usage Instructions
1. **Set up the environment:**  
   Install dependencies using:
   ```bash
   module load miniforge
   conda env create -f fine-tune-dev-jup-env.yaml
   source activate <env-name>
   # If you don't have permissions for creating the environment you can use this one: `workshop-adding-knowledge-to-llms-jupyter`
   # module load miniforge
   # source activate workshop-adding-knowledge-to-llms-jupyter
   # which pip # Check that the python path is correct
   ```

2. **Launch Jupyter Notebook SLURM script:**  
   Start the notebook server using:
   ```bash
   sbatch submit_initialize_jupyter_notebook.sh
   ```
   Then, export the port (e.g. 8888) from Compute Nodes to Login Nodes and from Login nodes to your Local. Once in your local you can open in your browser the jupyter notebook in: `localhost:8888` and open the notebook that you want to work with.
Use those steps to export the connection to your local:
* [From Login Nodes to Compute Node](http://supportkc.bsc.es/supportkc/docs/remote_connections/#create-a-connection-from-the-login-node-to-the-compute-node)
* [From Local computer to Login Nodes](http://supportkc.bsc.es/supportkc/docs/remote_connections/#create-a-connection-from-your-local-computer-to-the-login-node)

or simply run that script `connect_to_jupyter_notebook.sh` in your Local changing the variables defined at the beginning of the file:
* SERVER_PORT=8888
* PRIVATE_DIR="/home/bsc/bscUSER/sockets"
* HPC_USERNAME="bscUSER"
* HPC_LOGIN_NODE="alogin1.bsc.es"
* COMPUTE_NODE="as01r2b22"



## Notes
- Ensure that **MareNostrum 5** resources are available before execution.
- You will need to download yourself the models that you want to use from HuggingFace and Datasets.
- Ensure to change the paths defined at the beginning of each Jupyter Notebook Demo (to use and store the Fine-tuned models in your home/scratch/projects):
```bash
# Define Environment Variables
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["DATA_PATH"] = "/gpfs/scratch/bsc99/ai_operations/train/workshop/CINECA/datasets/ChatDoctor-dataset/data/"
os.environ["MODEL_PATH"] = "/apps/ai-hub/models/text-models/google/gemma-2/gemma-2-2b-it"
os.environ["FULL_FT_MODEL_PATH"] = "/gpfs/scratch/bsc99/ai_operations/train/workshop/CINECA/FT-models/full_model_chatdoctor_gemma-2-2b-it"
``` 
- Ensure you have the model `google/gemma-2-2b-it` downloaded from [Hugging Face Gemma Model](https://huggingface.co/google/gemma-2-2b-it).
- Ensure you have the dataset `lavita/ChatDoctor-HealthCareMagic-100k` downloaded from [Hugging Face Dataset](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k)


## Contact
For further assistance, reach out to **info@minerva4ai.eu**.


