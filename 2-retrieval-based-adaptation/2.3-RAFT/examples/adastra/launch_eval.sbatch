#!/bin/bash
#SBATCH --nodes=2
#SBATCH --account=dci
#SBATCH --constraint=MI300
#SBATCH --job-name=raft_eval
#SBATCH --output=./logs/eval_lora_all.out
# SBATCH --error=./logs/eval_lora_all.out
#SBATCH --time=24:00:00
#SBATCH --exclusive

source ./examples/adastra/.env


srun --ntasks-per-node=4 \
    --cpus-per-task=8 \
    --   python evaluate.py \
    --use_judge \
    --judge_reasoning_effort none \
    --judge_api_url http://a1000-hsn0:8000/v1/chat/completions \
    --eval_path      data/raft_dataset_eval.jsonl \
    --docs_path      data/chunks.jsonl \
    --base_model_2b ${HF_CACHE}/Qwen/Qwen3.5-2B \
    --base_model_9b ${HF_CACHE}/Qwen/Qwen3.5-9B \
    --base_model_27b ${HF_CACHE}/Qwen/Qwen3.5-27B \
    --ft_2b_path     outputs/qwen3_2b_raft_ft/best_model \
    --ft_9b_path     outputs/qwen3.5_9b_raft_ft/best_model \
    --output_path    results/eval_results_lora.json \
    --large_model_conditions baseline_27b rag_27b \
    --conditions  baseline_27b rag_27b baseline_27b rag_27b baseline_2b rag_2b ft_2b rag_oracle_2b ft_oracle_2b  baseline_9b rag_9b ft_9b  rag_oracle_9b ft_oracle_9b  