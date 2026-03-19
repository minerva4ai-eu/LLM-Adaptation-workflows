# LLM-Adaptation-workflows
Collection of concise, practical examples demonstrating **modern LLM adaptation workflows**. This repository is organized by technique, with each folder showcasing a specific class of adaptation patterns used to customize Large Language Models for tasks, domains, and real-world systems.

---

## 📁 Repository Structure

Each major adaptation strategy is organized as a top-level folder:

```text
LLM-Adaptation-workflows/
├── 1-instruction-task-adaptation/
│   ├── 1.1-instruction-tuning/
│   └── 1.2-continual-instruction-tuning/
│
├── 2-retrieval-based-adaptation/
│   ├── 2.1-HPC-RAG-chatbot/
│   ├── 2.2-rag/
│   ├── 2.3-raft/
│   ├── 2.4-multi-context-processing/
│   └── 2.5-tool-calling/
│
├── 3-parameter-efficient-finetuning/
│   ├── 3.1-lora/
│   └── 3.2-qlora/
│
├── 4-domain-data-adaptation/
│   ├── 4.1-dapt/
│   └── 4.2-tapt/
│
├── 5-knowledge-transfer/
│   └── 5.1-knowledge-distillation/
│
├── 6-feedback-based-adaptation/
│   ├── 6.1-rlhf/
│   └── 6.2-reward-model-finetuning/
│
├── 7-additional-workflows/
│   ├── 7.1-prompt-engineering/
│   ├── 7.2-instruction-retrieval-hybrid/
│   ├── 7.3-multi-agent-systems/
│   └── 7.4-autonomous-agents/
│
└── README.md
```


### 1. Instruction & Task-Oriented Adaptation
Techniques that improve instruction-following and task performance.

- **1.1-Instruction Tuning (IT)**  
  Fine-tuning on instruction–response datasets to align model behavior with user intent.

- **1.2-Continual Instruction Tuning**  
  Incremental adaptation over time while minimizing catastrophic forgetting.

---

### 2. Retrieval-Based Adaptation
Methods that augment LLMs with external or dynamic knowledge.
- **2.1-serve-LLMs-vLLM-and-RAG**: How to serve a LLM using vLL framework for inference servers and create a RAG for `.pdf`, `.txt` or `.md` documents
- **2.2-HPC-RAG-Chatbot:** HPC Appilication for a chatbot that utilizes the power of LLM inference in combination with technieques of Retrival Augmented Generation (RAG).
- **2.3-RAFT (Retrieval-Augmented Fine-Tuning):** Integrates retrieval mechanisms directly into the fine-tuning process.
- **2.4-Multi-Context Processing:** Enables reasoning across multiple documents or contexts simultaneously.
- **2.5-Tool Calling:** Allows models to invoke external tools, APIs, or functions as part of inference.

---

### 3. Parameter-Efficient Fine-Tuning
Efficient adaptation without updating all model parameters.

- **3.1-LoRA (Low-Rank Adaptation)**  
  Adds low-rank matrices to adapt large models with minimal compute and memory.

- **3.2-PEFT**  
  Inserts small, trainable modules into transformer layers.

---

### 4. Domain & Data-Specific Adaptation
Specializing LLMs for specific domains or tasks.

- **4.1-Domain-Adaptive Pre-Training (DAPT)**  
  Continued pre-training on domain-specific corpora.

- **4.2-Task-Adaptive Pre-Training (TAPT)**  
  Pre-training on task-specific data prior to fine-tuning.

---

### 5. Knowledge Transfer
Transferring capabilities across models.

- **5.1-Knowledge Distillation**  
  Training smaller “student” models using outputs or representations from larger “teacher” models.

---

### 6. Reinforcement & Feedback-Based Adaptation
Learning from feedback, preferences, and rewards.

- **6.1-Reinforcement Learning from Human Feedback (RLHF)**  
  Aligning models using human preference data.

- **6.2-Reward Model-Based Fine-Tuning**  
  Optimizing outputs using learned or heuristic reward functions.

---

### 7. Additional Adaptation Workflows
Advanced and hybrid approaches.

- **7.1-Prompt Engineering / Prompt Tuning**  
  Steering model behavior via prompts without modifying weights.

- **7.2-Instruction + Retrieval Hybrids**  
  Combining instruction-following with retrieval for improved reasoning and factuality.

- **7.3-Multi-Agent LLM Systems**  
  LLMs acting as cooperative or specialized agents within workflows.

- **7.4-Autonomous Agents**  
  Long-running systems that plan, reason, and execute multi-step actions toward a goal.

---

## 📄 License

This project is licensed under the [GNU General Public License v3.0 (GPL-3.0)](https://www.gnu.org/licenses/gpl-3.0.en.html).  
You are free to use, modify, and distribute this code, provided that any derivative works are also released under the same license. Commercial and non-commercial use is allowed under the GPL-3.0 terms.

---

### 💬 Suggestions and Feedback

If you have any suggestions or would like to contribute improvements to this repository, please contact us at **minerva_support@bsc.es**.


---

### 📚 References

[1] **vLLM:** Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., ... & Stoica, I. (2023, October). Efficient memory management for large language model serving with pagedattention. In Proceedings of the 29th symposium on operating systems principles (pp. 611-626).

[vLLM GitHub](https://github.com/vllm-project/vllm) and  [vLLM Benchmarks GitHub](https://github.com/vllm-project/vllm/tree/main/benchmarks)

[2] How to serve LLMs using vLLM and create a simple RAG application in MareNostrum 5 [AI-Support serve-LLMs-vllm-and-RAG](https://gitlab.bsc.es/ai-support/serve-llms-vllm-and-rag)

[3] Chatbot implemented in MareNostrum 5 (2.2-HPC-RAG-Chatbot) [AI-Support HPC-RAG](https://gitlab.bsc.es/ai-support/hpc-rag) 

[4] ashworks1706. (2023). RLHF from scratch tutorial notebook [Google Colab Notebook](https://colab.research.google.com/github/ashworks1706/rlhf-from-scratch/blob/main/tutorial.ipynb) or [GitHub](https://github.com/ashworks1706/rlhf-from-scratch/)

[5] Ha, V. Q. (2025, August 7). Building an RLHF pipeline for LLMs: A beginner-friendly tutorial. [Medium.](https://medium.com/@vi.ha.engr/building-an-rlhf-pipeline-for-llms-a-beginner-friendly-tutorial-21112bfcff9b)

[6] [MINERVA Best Practices guide](https://github.com/minerva4ai-eu/best-practice-guides/tree/main)

---



