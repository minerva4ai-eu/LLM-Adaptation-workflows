# README

## Overview
This project demonstrates how to serve the **Llama3.1-405B** model on **MareNostrum 5** using the **vLLM framework (version 0.6.6.post1)** for inference. Additionally, it showcases how to build a **Retrieval-Augmented Generation (RAG)** system utilizing support data from `.txt` files, **FAISS vector database**, and the **previously served model's API**.

## Files Explanation

### 1. `environment_requirements.yaml`
This file contains the necessary dependencies required to set up the environment for serving and using the Llama3.1-405B model. It includes packages related to:
- `Jupyter Notebook` for running example notebook
- `FAISS` for vector search
- Other essential libraries for inference and RAG implementation


### 2. `run_cluster.sh`
A shell script that facilitates the setup and execution of ray cluster for serving the model on **MareNostrum 5**. It includes:
- Cluster resource allocation commands
- Configuration settings required for efficient execution


### 3. `serving-jupyter-notebook-demo.ipynb`
A Jupyter Notebook demonstrating:
1. **Serving Llama3.1-405B** using the `vLLM` framework.
2. Performing **model inference** once the API is up and running.
3. Building a **RAG system** by:
   - Extracting support data from `.txt` files.
   - Storing embeddings in a **FAISS vector database**.
   - Using the **served model API** for retrieval-augmented responses.
ing **model inference** once the API is up and running

### 4. `submit_initialize_jupyter_notebook.sh`
A script to initialize a Jupyter Notebook server on **MareNostrum 5**. This allows users to interact with the notebook remotely. The script typically includes:
- Resource allocation settings
- Jupyter server initialization commands


## Usage Instructions
1. **Set up the environment:**  
   Install dependencies using:
   ```bash
   conda env create -f environment_requirements.yaml
   conda activate <env-name>
   ```


2. **Launch Jupyter Notebook:**  
   Start the notebook server using:
   ```bash
   sbatch submit_initialize_jupyter_notebook.sh
   ```
   Then, export the port () and open the notebook `serving-jupyter-notebook-demo.ipynb` to interact with the model and RAG system.


## Notes
- Ensure that **MareNostrum 5** resources are available before execution.
- The `vLLM` framework version **0.6.6.post1** is specifically used for compatibility with Llama3.1-405B and you will need to download the image from his repository. For more details, visit the [vLLM repository](https://hub.docker.com/r/vllm/vllm-openai/tags).
- Ensure you have the model Llama-3.1-405B downloaded from [Hugging Face](https://huggingface.co/meta-llama/Llama-3.1-405B).
- The RAG system relies on **FAISS** for efficient retrieval, so ensure that the support `.txt` files contain relevant data for indexing.


## Contact
For further assistance, reach out to **support@bsc.es**.

