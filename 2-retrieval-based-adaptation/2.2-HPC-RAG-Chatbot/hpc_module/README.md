# HPC RAG Chat Module

This folder contains the necessary files for creating an HPC module that provides a command-line chat interface to communicate with RAG-LLM applications running on compute nodes and forwarded to login nodes.

## Overview

The HPC RAG Chat Module enables users to interact with Large Language Models (LLMs) enhanced with Retrieval-Augmented Generation (RAG) through a convenient command-line interface. The module handles the complexity of connecting to RAG services running on compute nodes and exposed through port forwarding to login nodes.

## Architecture
<pre> 
┌───────────────────┐     ┌───────────────────────────────────────┐
│    Login Node     │     │         Head Compute Node(s)          |
|                   |     | ┌──────────────┐                      │
│                   │     │ |   RAG API    |        ┌───────────┐ │
│  hpc_rag command  │────▶│ |  (port 7777) |  ────▶ │ Vector DB | │
│   (port 7780)     │     │ └──────────────┘        │(port 3322)| │
│                   │     │ ┌──────────────┐        └───────────┘ │
│   Direct LLM      │────▶│ |   vLLM API   |              │       │
│   (port 7781)     │     │ |  (port 8080) |              │       │
│                   │     │ └──────────────┘              │       │
└───────────────────┘     └─────────|─────────────────────│───────┘
         │                          │                     │
         │                          │                     │
    User Interface          Model Serving           Knowledge Base
    
SSH Tunnel:                 Ray Cluster:            Document Store:
- Port forwarding           - Distributed serving   - Vectorized docs
- Command line chat         - GPU acceleration      - Semantic search
- Session management        - Load balancing        - Retrieval context
</pre>

## File Structure

```
hpc_module/
├── README.md              # This documentation
├── bin/                   # Executable scripts
│   ├── hpc_rag           # Main shell wrapper script
│   └── hpc_rag.py        # Python chat interface
└── hpc_rag/              # Module definition
    └── 1.0.0.lua         # Lmod module file
```

## Files Description

### `bin/hpc_rag` - Shell Wrapper
- **Purpose**: Initializes the environment and launches the Python chat interface
- **Key Features**:
  - Loads required system modules (`intel`, `impi`, `mkl`, `hdf5`, `python`)
  - Sets up Python environment paths
  - Configures BSC_CHAT_MODE for professional use
  - Launches the main Python application

### `bin/hpc_rag.py` - Python Chat Interface
- **Purpose**: Provides an interactive command-line chat interface
- **Key Features**:
  - **Multi-model support**: HPC-RAG and direct Llama-3.3-70B access
  - **Health checking**: Validates model availability before use
  - **Session management**: Maintains conversation history per session
  - **Streaming responses**: Real-time response display
  - **Error handling**: Graceful handling of API errors and timeouts
  - **History persistence**: Saves chat history to `~/.hpc_rag_history`

### `hpc_rag/1.0.0.lua` - Lmod Module Definition
- **Purpose**: Defines the HPC module for easy loading/unloading
- **Features**:
  - Adds `bin/` directory to user's PATH
  - Handles module conflicts
  - Provides help and version information

## Configuration

### Port Configuration
The module expects the following port forwarding setup:

```bash
# RAG API (forwarded from compute node:7777 to login node:7780)
RAG_LOGIN_API_PORT = 7780

# Direct LLM API (forwarded from compute node:8080 to login node:7781)  
LLAMA_LOGIN_API_PORT = 7781
```


### Model Configuration
```python
MODELS_DIR = "/gpfs/scratch/bsc99/ehpc120/models_registry/"
MODEL_NAME = "Llama-3.3-70B-Instruct"
```

## How to Adapt This Module

### 1. **Customize for Your Environment**

#### Update Paths and Ports
Edit `bin/hpc_rag.py`:

```python
# Modify these constants for your setup
MODELS_DIR = "/path/to/your/models/"
MODEL_NAME = "Your-Model-Name"
RAG_LOGIN_API_PORT = 7780  # Your RAG API forwarded port
LLAMA_LOGIN_API_PORT = 7781  # Your LLM API forwarded port
```

#### Update Module System
Edit `bin/hpc_rag`:

```bash
# Replace with your cluster's modules
module purge > /dev/null 2>&1 && module load gcc cuda python > /dev/null 2>&1
```

### 2. **Modify Module Definition**

Edit `hpc_rag/1.0.0.lua`:

```lua
-- Update paths for your cluster
local modules_path = "/your/cluster/modules/path/"
local name    = "your_rag_module"
local version = "1.0.0"

-- Add additional environment variables if needed
setenv("YOUR_API_KEY", "value")
setenv("YOUR_MODEL_PATH", "/path/to/models")
```

### 3. **Extend API Support**

Add new models to `API_MAPPING` in `bin/hpc_rag.py`:

```python
API_MAPPING = {
    "HPC-RAG": {
        "port": RAG_LOGIN_API_PORT,
        "model_path": os.path.join(MODELS_DIR, MODEL_NAME),
        "display": "HPC-RAG (Text2Text)",
    },
    "Your-New-Model": {
        "port": MODEL_LOGIN_API_PORT,  # Your new model's port
        "model_path": os.path.join(MODELS_DIR, MODEL_NAME),
        "display": "Your New Model Description",
    },
}
```

### 4. **Custom Health Checks**

Modify the `check_model_health()` function:

```python
def check_model_health():
    health_status = {}
    for model, details in API_MAPPING.items():
        try:
            # Customize health check endpoint
            response = requests.get(
                f"http://localhost:{details['port']}/health", 
                timeout=5
            )
            health_status[model] = response.status_code == 200
        except:
            health_status[model] = False
    return health_status
```

## Installation Steps

### 1. **Set Up Directory Structure**

```bash
# Create module directory on your cluster
mkdir -p /apps/modules/hpc_rag/1.0.0/bin
```

### 2. **Copy and Customize Files**

```bash
# Copy files to module location
cp bin/* /apps/modules/hpc_rag/1.0.0/bin/
cp hpc_rag/1.0.0.lua /apps/modules/hpc_rag/

# Make executables
chmod +x /apps/modules/hpc_rag/1.0.0/bin/hpc_rag
chmod +x /apps/modules/hpc_rag/1.0.0/bin/hpc_rag.py
```

### 3. **Update Module System**

```bash
# Add to your module path (if not already included)
export MODULEPATH=/apps/modules:$MODULEPATH
```

## Usage

### Loading the Module
```bash
module load hpc_rag/1.0.0
```

### Starting the Chat Interface
```bash
hpc_rag
```

### Expected Workflow
1. **Model Selection**: Choose from available healthy models
2. **Interactive Chat**: Type messages and receive streaming responses
3. **Session Management**: Conversation history is maintained
4. **Graceful Exit**: Use Ctrl+C or EOF to exit

### Example Session
```bash
$ module load hpc_rag/1.0.0
$ hpc_rag

Welcome to the interactive Chatbot! Choose one of the available healthy models:
    0: HPC-RAG (Text2Text)
    1: Llama-3.3-70B-Instruct (Text2Text)

Select a model by entering the number: 0
You selected: HPC-RAG

User > How do I submit a SLURM job?
Assistant > To submit a SLURM job, you can use the `sbatch` command...
```

## Advanced Customization

### Adding Authentication
Secure the APIs byt provided a an authorization layer, like user token authentication
```python
# Add to the headers in chat functions
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.getenv('API_TOKEN')}"
}
```

### Custom Response Processing
```python
# Modify the response streaming logic
for chunk in response.iter_content(chunk_size=2048, decode_unicode=True):
    if chunk:
        # Add custom processing here
        processed_chunk = custom_process(chunk)
        print(f"{processed_chunk}", end="", flush=True)
```

### Multiple Endpoint Support
```python
# Support different API endpoints
API_ENDPOINTS = {
    "chat": "/chat",
    "completion": "/v1/completions", 
    "embedding": "/v1/embeddings"
}
```

## Troubleshooting

### Common Issues

1. **Port Connection Errors**
   - Verify port forwarding is active
   - Check firewall settings
   - Ensure RAG services are running on compute nodes

2. **Module Loading Issues**
   - Verify MODULEPATH includes your module directory
   - Check file permissions on module files
   - Validate Lua syntax in module definition

3. **Python Environment Issues**
   - Ensure required packages are installed: `requests`, `prompt_toolkit`
   - Verify Python path configuration
   - Check system module compatibility

### Health Check Debugging
```bash
# Test API endpoints manually
curl -X GET http://localhost:7780/health
curl -X GET http://localhost:7781/health
```

## Dependencies

### System Requirements
- **Lmod**: Module system for loading/unloading
- **Python 3.x**: With required packages
- **Network Access**: To compute nodes via port forwarding

### Python Packages

The provided interactive python chat interface, requires the packages _**requests**_  & _**prompt_toolkit**_ to be installed in system python installation.

```bash
pip install requests prompt_toolkit
```

## Contributing

To extend this module:

1. **Fork the structure**: Copy the directory structure
2. **Customize configuration**: Update ports, paths, and model definitions
3. **Test thoroughly**: Verify health checks and API connections
4. **Document changes**: Update this README with your modifications

## Security Considerations

- **API Access**: Implement proper authentication if deploying in production
- **Port Security**: Ensure port forwarding is restricted to authorized users
- **Input Validation**: Consider adding input sanitization for production use
- **Logging**: Implement appropriate logging for audit trails

---

This module provides a solid foundation for creating HPC-integrated chat interfaces. Adapt the configuration and extend the functionality to meet your specific cluster and use case requirements.