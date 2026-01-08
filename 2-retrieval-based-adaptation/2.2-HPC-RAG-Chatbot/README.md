# HPC-RAG 🚀

## Table of Contents 📚

- [Description](#description)
- [Stack](#stack)
- [RAG](#rag)
  - [Environment](#environment)
    - [Miniforge](#miniforge)
    - [Singularity](#singularity)
- [Documentation [BSC example]](#documentation-bsc-example)
- [Usage](#usage)
  - [1. Install miniforge environment](#1-install-miniforge-environment)
  - [2. Build singularity images](#2-build-singularity-images)
  - [3. Launch slurm job](#3-launch-slurm-job)
    - [Environment Variables](#environment-variables)
  - [4. Generate documentation](#4-generate-documentation)
  - [5. Populating database for the first time](#5-populating-database-for-the-first-time)
  - [6. Creating an HPC module](#6-creating-an-hpc-module)

---

<a id="description"></a>
## Description 📝

This repo implements an HPC Appilication for a chatbot that utilizes the power of LLM inference in combination with technieques of Retrival Augmented Generation (RAG). 

Designed and built by the the BSC AI Support Teams, it serves as a benchmark example of how to implement LLM adaptation workflows in the context of HPC.

Our initial effort focuses on creating a production ready HPC module. This module would provide the user with a command line tool for a command line chat interface.

<a id="stack"></a>
## Stack 🧰
* miniforge-conda 24.3.0
* python 3.12
* ray 2.42.1
* llama-index 0.12.17
* vllm 0.7.2
* weaviate-client 1.31.1
* weaviate-server 1.30.0-rc.0
* singularity-ce version 3.11.5
* flask 3.1.0
* cuda 12.x

<a id="rag"></a>
## RAG 🔎

The implementation of RAG is included in folders and files:
* 📁 vdb/ &emsp;&emsp;&emsp;&emsp;&ensp; Vector DB (Weaviate) client and utilities
* 📁 engine/  &emsp;&emsp;&emsp;&nbsp; Python code 
* 📁 serve-rag/ &emsp;&emsp; Shell and SLURM scripts for HPC deployment (VLLM)

<a id="environment"></a>
### Environment 🛠️

Inside file ```serve-rag/.env``` are defined, in a grouped manner, all necessary envirnment variables.

<a id="miniforge"></a>
#### Miniforge 🐍
Run ```bash install.sh``` to install the virtual environment with all necessary requirements into a folder named ```./.env```. 

Our solution uses ```miniforge```. 

<a id="singularity"></a>
#### Singularity 📦

Even though a local virtual environment is provided, we choose to use singularity containers for deploying in a productions stage. Main advantage of using singularity containers is avaiding to include any unplanned code changes to our code into thr executed slurm job.

Under folder ```imgs/``` are included ```.def``` files:
* 📄 ```rag.def```: Singularity definition file that creates container for the core environment containing all libraries and local code
* 📄 ```weaviate.def```: Singularity definition file that basically translates the docker image of weaviate vector db to singularity container. We use this to launch our database server.


<a id="documentation-bsc-example"></a>
## Documentation [BSC example] 📖

In the folder ```documentation/scrapers``` are located the implementations of class:
* 🧩 ```BSCDocumentationScraper``` : Is a custom class that scrapes BSC public user documentation, saves in text and json format and can read those saved files from disk.

This class is provided as part of our end-to-end example of a RAG system, where the documents stored in our database are also produced in the same process.

<a id="usage"></a>
### Usage ▶️

<a id="1-install-miniforge-environment"></a>
#### 1. Install miniforge environment 🐍

To install a local virtual environment under path ```./.venv``` run:
```
bash install.sh
```
<a id="2-build-singularity-images"></a>
#### 2. Build singularity images 📦

To create the necessary singularity images, follow:

* To create the Weaviate database server image run <br>
    ```singularity build imgs/weaviate.sif imgs/weaviate.def```
* To create the core code RAG image run <br>
```singularity build imgs/rag.sif imgs/rag.def```

<a id="3-launch-slurm-job"></a>
#### 3. Launch slurm job 🚀

Before running anything take a careful look at the file ```serve-rag/.env``` which contains the definition of all necessary environment variables. Make sure you have set them all correctly, before moving to the next steps.

<a id="environment-variables"></a>
#### Environment Variables ⚙️
<hr>

Based on the `.env` file, here's a comprehensive list of all necessary environment variables organized by their usage:

#### **Development Environment** 🧑‍💻
- **`VENV_PATH_ACTIVATE`** - Path to virtual environment activation script
- **`PYTHON_UNBUFFERED`** - Forces Python output to be unbuffered (set to 1)

#### **Container Images** 📦
- **`HOST_RAG_IMAGE`** - Path to RAG Singularity container image (rag-pip.sif)
- **`HOST_VDB_IMAGE`** - Path to Weaviate vector database Singularity image

#### **File Paths & Directories** 📁
- **`HOST_WEAVIATE_DATA`** - Directory for Weaviate database persistence
- **`BSC_USER_DOCUMENTATION`** - Path to scraped BSC user documentation pages
- **`ROOT_PATH`** - Absolute path to directory hpc-rag/, root of current repository
- **`MODELS_DIR`** - Absolute path to directory containing ML models registry

#### **Model Configuration** 🧩
- **`MODEL_NAME`** - Name of the language model to use (Llama-3.3-70B-Instruct)
- **`HF_EMBED_PATH`** - Path to HuggingFace embedding model (E5-large-v2)
- **`HF_RERANKER_PATH`** - Path to reranker model (ms-marco-MiniLM-L-6-v2)

#### **Network Ports** 🔌
- **`VLLM_PORT`** - Port for vLLM model serving (8080)
- **`RAG_API_PORT`** - Port for RAG API service (7777)
- **`MODEL_API_PORT`** - Port for model API service (7778)
- **`WEAVIATE_PORT`** - Port for Weaviate database (3322)
- **`GRPC_PORT`** - gRPC port for Weaviate (50051)

#### **External Port Forwarding** 🌐
- **`EXPORT_RAG_API_PORT`** - External port for RAG API access (7780)
- **`EXPORT_VLLM_PORT`** - External port for vLLM access (7781)

#### **Database Configuration** 🗄️
- **`WEAVIATE_HOST`** - Weaviate database hostname (localhost)

#### **API Configuration** 🔗
- **`VLLM_API_URL`** - Complete URL for vLLM API (uses VLLM_PORT)

#### **Logging** 📝
- **`RAG_API_LOGS_PATH`** - Log file path for RAG API
- **`VLLM_API_LOGS_PATH`** - Log file path for vLLM API

> ⚠️ **Important**
>
> Make sure to set environment variables ```MODELS_DIR``` & ```ROOT_PATH``` before running the job.


### **Required for Deployment:** ✅
- All file paths must exist on the target system
- Container images (`.sif` files) must be built and accessible
- Model files must be present in the specified directories
- Network ports must be available and not blocked by firewalls

For deploying the complete RAG pipline, including the complete stack of Weaviate DB, VLLM with Llama-3.3-70B-Instruct and the chat API, run:

```
bash serve-rag/slurm_submit_parameterized.sh -m Llama-3.3-70B-Instruct -n 1 -g 4 -p 0
```

The Llama-3.3-70B-Instruct we chose for our LLM backend can be adequately served on Marenostrum5 on one ACC node with 4 H100 GPUs and 80 CPUs per node.

The launcher bash schript ```slurm_submit_parameterized.sh``` needs the inputs:
* ```-m``` for the folder name of the LLM to be served with vLLM. The folder must exist inside ```$MODELS_DIR```.
* ```-n``` for the number of nodes to use
* ```-g``` for the number of gpus per node
* ```-p``` for the parallelization technique (see  ```serve_wrap.sh```)
The launcher will subsequntly call scripts:
* ```serve_wrap.sh```: sbatch script that launches the slurm job
* ```run_ray.sh```: sets up our Ray cluster of nodes to use as backend for vLLM
* ```serve_vllm.sh```: launches the vLLM inference server with the provided model
* ```serve_rag.sh```: launches the RAG pipeline's engine api, the main API for our chat setup

📡 The RAG API will be served on *localhost:7777* of the compute node Ray Cluster's master node.


The following are signs of successful execution ✅:

* _serve-rag/jobs-logs/<model name>/nodes-X-gpus-Y--<job-id>/log.out_

    Successful deployment of Ray Cluster (in this example the cluster is only 1 MareNostrum5 nodes, but if more were requested then all number would be multiples)

    ```
    Found 1 alive nodes on ray cluster...
    All worker nodes are healthy and ready! Ray cluster is up and running
    ======== Autoscaler status: 2025-10-27 15:56:24.048504 ========
    Node status
    ---------------------------------------------------------------
    Active:
    1 node_3d60bebd25cd82ade82963ce9db2b8b6ad371b44f30dcf125b59dee3
    Pending:
    (no pending nodes)
    Recent failures:
    (no failures)

    Resources
    ---------------------------------------------------------------
    Usage:
    0.0/80.0 CPU
    0.0/4.0 GPU
    0B/320.56GiB memory
    0B/141.37GiB object_store_memory

    ```
    ```
    INFO 10-27 16:00:57 launcher.py:21] Available routes are:
    INFO 10-27 16:00:57 launcher.py:29] Route: /openapi.json, Methods: GET, HEAD
    INFO 10-27 16:00:57 launcher.py:29] Route: /docs, Methods: GET, HEAD
    INFO 10-27 16:00:57 launcher.py:29] Route: /docs/oauth2-redirect, Methods: GET, HEAD
    INFO 10-27 16:00:57 launcher.py:29] Route: /redoc, Methods: GET, HEAD
    INFO 10-27 16:00:57 launcher.py:29] Route: /health, Methods: GET
    INFO 10-27 16:00:57 launcher.py:29] Route: /ping, Methods: POST, GET
    INFO 10-27 16:00:57 launcher.py:29] Route: /tokenize, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /detokenize, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/models, Methods: GET
    INFO 10-27 16:00:57 launcher.py:29] Route: /version, Methods: GET
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/chat/completions, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/completions, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/embeddings, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /pooling, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /score, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/score, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /rerank, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v1/rerank, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /v2/rerank, Methods: POST
    INFO 10-27 16:00:57 launcher.py:29] Route: /invocations, Methods: POST
    Checking if vllm service is ready (attempt 21/60)...
    [32mINFO[0m:     127.0.0.1:37016 - "[1mGET /health HTTP/1.1[0m" [32m200 OK[0m
    Response code: 200
    VLLM engine is ready and model is served!
    ```
* _serve-rag/jobs-logs/<model name>/nodes-X-gpus-Y--<job-id>/log.status_ prints out ```RAG-ready```

*   From a login node, we forwarded our RAG API (in the default implementaion EXPORT_RAG_API_PORT=7780)
    ```
    curl http://localhost:7780

    # Expected response
    {"active":true,"status":"healthy","version":"version-skipped"}

    ```


<a id="4-generate-documentation"></a>
#### 4. Generate documentation 📝

Now, everything is setup and by running ```squeue``` we sould see our job running:
```
sqeueu
```
```
JOBID       PARTITION       NAME        USER    ST  TIME    NODES   NODELIST(REASON)
31133281        acc              HPC-RAG    <usedid>  R    00:10:11      1              as02r1b22
```

However, the vector database is still empty. In our example, we want to scrape BSC publicly available user documentation and use that information to populate our database. To do that run:
```
# Assuming that the machine you are running has access to the internet
source activate_with_env.sh
python -m documentation.scrapers.bsc

```
Or
```
module load singularity # if running on HPC
singularity exec \ 
    --env-file ./serve-rag/.env \
    ./imgs/rag.sif \
    python -m documentation.scrapers.bsc
```

For convenience we provide a pre-scraped version of that documentation website under the path: ```documentation/scraped_pages/bsc/user_documentation```


<a id="5-populating-database-for-the-first-time"></a>
#### 5. Populating database for the first time 🗃️

First ssh into the Head Node:
```
ssh <head node>

cd </path/to/repo/root>

source activate_with_env.sh

python -m engine.indexing.run --create

```
Or
```
ssh <head node>

module load singularity

singularity exec \
    --network host \
    --nv \
    --pwd /app \
    --env-file <path/env/file> \
    <path/to/rag/singularity/image>
    python -m engine.indexing.run --create

```


For more database functionalities and options run 
```
python -m engine.indexing.run --help
``` 
or read in more detail the code for the module _**engine/indexing/run.py**_.

In addition, some important database functionalities are implemented inside folder _**vdb/**_:

* _**vdb/migrations/migrate.sh**_: is an abstraction to run any type of database migration, log the runs and in the process create backups of the entire database to roll back to, if necessary
* _**vdb/migrations/restore.sh**_: given a database backup identifier, restores the database to that state

<a id="6-creating-an-hpc-module"></a>
#### 6. Creating an HPC module 🧩

In folder **_hpc_module/_**  the definition of a Lmod HPC module and the executable application of it are provided. More detailed information on how to use these files and how to setup the final HPC chat module are included in the file **_hpc_module/README.md_**