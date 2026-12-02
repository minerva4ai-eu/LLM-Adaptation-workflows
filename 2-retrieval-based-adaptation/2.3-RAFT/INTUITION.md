# RAFT

## Intuition
RAFT, or Retrieval Augmented Fine-Tuning, is a method that draws on the complementary strengths of Retrieval-Augemented Generation (RAG) and supervised fine-tuning. It is designed to improve a model's ability to navigate and extract information from a specific corpus of documents, with the objective of enhancing performance in open-book question-answering settings.

To build intuition around this approach, the original paper [1] proposes an illustrative analogy based on exams. Supervised fine-tuning can be compared to a closed-book exam: the model, like a student, has studied the material in advance and must answer solely from memorized knowledge, without access to external resources. Conventional RAG, by contrast, resembles an open-book exam taken without studying: the model has access to reference documents at inference time but lacks the contextual understanding required to identify and exploit the relevant information efficiently. RAFT combines both paradigms, corresponding to an open-book exam for which the student has also studied. In practical terms, this means the model develops, through fine-tuning, an internalized understanding of the domain, enabling it to anticipate what kind of information is needed, while retaining the ability to consult and cite source documents at inference time, thereby ensuring that generated answers remain precise, grounded and traceable to their source. 

Given the rapid progress of ever-larger foundation models and increasingly sophisticated RAG pipelines, one might reasonably question the relevance of RAFT. However, this concern overlooks a key practical constraint: deploying frontier-scale models or state-of-the-art architectures is often infeasible in production environments with constraints, or cost considerations. In this context, RAFT offers a compelling alternative: by explicitely training a smaller model to reason over and exploit domain-specific documents, it allows practitionners to adapt compact models to narrow domain and approximate one would otherwise expect only from a larger, more capable model paired with state of the art RAG pipeine. RAFT can therefore be understood not as a replacement for scale, but as an efficiency layer, a means of closing the performance gap for organizations or people operating under tighter computational budgets. 

## Testing Idea 
To test this hypothesis in practice, an evaluation pipeline was built around the Qwen3.5 model family (2B, 9B and 27B). Fine-tuning relies on LoRA [2], which gets close to full fine-tuning quality while using far less memory, a natural fit for the resource-constrained scenario this use case is meant to reflect. Once trained, the LoRA adapters are merged back into the base model to produce a standard, deployable checkpoint.

The evaluation compares several setups, with one central question: can a model fine-tuned with RAFT match a larger model that relies on plain RAG? Concretely, the 2B model fine-tuned with RAFT is compared against the 9B model with plain RAG, and the 9B model fine-tuned with RAFT against the 27B model with plain RAG. The 2B model is evaluated with no context (baseline), with BM25-retrieved context but no fine-tuning (RAG), and after RAFT fine-tuning with the same retrieved context (RAFT). The 9B model is evaluated under the same three conditions, and the 27B model, which is never fine-tuned, serves as a no-context and RAG reference. To separate the quality of the model from the quality of retrieval, each RAG and RAFT condition is also run in an "oracle" variant, where the context contains the gold chunk together with distractor chunks. Answers are scored with lexical metrics (ROUGE-L, BLEU-4, Exact Match, reference containment) and a semantic one, an LLM judge scoring answers from 1 to 5, while BM25 Recall@4 tracks how often the retriever finds the right chunk. The goal is straightforward: check whether the RAFT-tuned 2B model gets close to, or beyond, the 9B and 27B models used with plain RAG, which would support the idea that RAFT is a solid option for deploying smaller, domain-adapted models under tight compute budgets.

## Results on the Adastra and Frontier documentation

The pipeline was applied to a corpus made of the Adastra (CINES) and Frontier (OLCF) user documentation. Evaluation questions were generated from chunks held out from training, so no evaluation chunk was used as a question source during fine-tuning. Scores are computed on 301 held-out questions. The LLM-judge score ranges from 1 to 5 (higher is better); the *Tag* rate, i.e. the share of fine-tuned outputs that follow the expected `<ANSWER>:` format, is 99.7% for `ft_2b` and 100% for the other fine-tuned conditions. BM25 Recall@4 is 0.794 in every retrieval condition, meaning the gold chunk is among the four retrieved documents for roughly four questions out of five.

**Realistic setting (BM25 top-4 retrieval)**

| Condition | Model | ROUGE-L | BLEU-4 | EM | Judge |
|---|---|---|---|---|---|
| Baseline (no context) | 2B | 0.126 | 0.010 | 0.000 | 1.39 |
| RAG | 2B | 0.225 | 0.023 | 0.000 | 3.59 |
| **RAFT** | **2B** | **0.507** | **0.172** | **0.047** | **3.77** |
| Baseline (no context) | 9B | 0.153 | 0.015 | 0.000 | 1.02 |
| RAG | 9B | 0.253 | 0.029 | 0.000 | 3.91 |
| RAFT | 9B | 0.525 | 0.184 | 0.050 | 4.04 |
| Baseline (no context) | 27B | 0.153 | 0.015 | 0.000 | 1.02 |
| RAG | 27B | 0.243 | 0.026 | 0.000 | 3.95 |

**RAFT versus the next larger model with plain RAG**

| Smaller model + RAFT | Larger model + plain RAG | ROUGE-L | BLEU-4 | Containment | EM | Judge (1–5) |
|---|---|---|---|---|---|---|
| **2B + RAFT** | | **0.507** | **0.172** | **0.057** | **0.047** | **3.77** |
| | 9B + RAG (4.5x larger) | 0.253 | 0.029 | 0.030 | 0.000 | 3.91 |
| **9B + RAFT** | | **0.525** | **0.184** | **0.063** | **0.050** | **4.04** |
| | 27B + RAG (3x larger) | 0.243 | 0.026 | 0.043 | 0.000 | 3.95 |

**Reading the results.** Access to documents is the biggest factor: adding BM25 context raises the 2B judge score from 1.39 to 3.59. RAFT then improves the model on every metric, and the table above shows the main finding: **at each size, the RAFT-tuned model is competitive with the next larger model used with plain RAG.**

- **2B + RAFT versus 9B + RAG.** The fine-tuned 2B model has about twice the ROUGE-L, about six times the BLEU-4 and a non-zero exact-match rate where the 9B model scores none. On the LLM judge it reaches 3.77 against 3.91, i.e. 96% of the quality of a model 4.5 times larger.
- **9B + RAFT versus 27B + RAG.** The fine-tuned 9B model goes one step further: it outperforms the 27B model on all lexical metrics (about twice the ROUGE-L, about seven times the BLEU-4) and also on the judge (4.04 against 3.95), with a model three times smaller. It is the best realistic configuration overall.

In practice, RAFT lets a model move down roughly one size class while keeping comparable, and sometimes better, answer quality. This is the case where it matters most: lower memory, faster inference and cheaper serving in resource-constrained deployments. The gap to the larger model on the judge is small and sign-changing (about -0.14 for 2B vs 9B, +0.09 for 9B vs 27B), so the fair summary is "on par" rather than "better" for judged quality, while the overlap metrics clearly favour RAFT.

The oracle conditions show where the benefit comes from. With the gold chunk guaranteed in the context, RAFT keeps the same judged quality as plain RAG (4.28 against 4.32 for 2B, 4.56 against 4.54 for 9B) while still gaining a lot on lexical metrics (ROUGE-L 0.309 → 0.554 for 2B). The judged improvement of RAFT therefore appears mostly when the context is noisy, which is consistent with its purpose: teaching the model to find the useful passage among distractors and to cite it. The fine-tuned models also follow the expected output format almost perfectly (`<ANSWER>:` tag in 99.7% to 100% of answers), which makes their outputs easy to parse and trace back to the source. Finally, retrieval remains a clear lever: BM25 finds the gold chunk among its top four results for 79% of the questions, so a stronger retriever (dense or hybrid search, reranking) would likely lift both RAG and RAFT further.

Overall, on the Adastra and Frontier documentation, RAFT lets each model compete with the next size up used with standard RAG: 2B + RAFT is on par with 9B + RAG, and 9B + RAFT matches or exceeds 27B + RAG, for a much smaller deployment footprint.

## References

[1] Zhang, T., Patil, S. G., Jain, N., Shen, S., Zaharia, M., Stoica, I., & Gonzalez, J. E. (2024). RAFT: Adapting Language Model to Domain Specific RAG. arXiv:2403.10131. https://arxiv.org/abs/2403.10131

[2] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685. https://arxiv.org/abs/2106.09685