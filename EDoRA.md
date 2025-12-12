# EDORA: Efficient Weight-Decomposed Low-Rank Adaptation via Singular Value Decomposition

**Authors:** Hamid Nasiri, Peter Garraghan  
[cite_start]**Affiliation:** School of Computing and Communications, Lancaster University, UK [cite: 663, 677]  
[cite_start]**Source:** arXiv:2501.12067v1 [cs.LG] 21 Jan 2025 [cite: 660]

## Abstract

[cite_start]Parameter-efficient fine-tuning methods, such as LoRA, reduce the number of trainable parameters[cite: 664]. [cite_start]However, they often suffer from scalability issues and differences between their learning pattern and full fine-tuning[cite: 665]. [cite_start]To overcome these limitations, we propose Efficient Weight-Decomposed Low-Rank Adaptation (EDORA): a novel PEFT method that decomposes pre-trained weights into magnitude and directional components[cite: 666]. [cite_start]By freezing low-rank matrices, initializing them by singular value decomposition (SVD), and introducing a small trainable matrix between them, EDORA achieves substantial reduction in trainable parameters while maintaining learning capacity[cite: 667]. [cite_start]Experimental results on the GLUE benchmark demonstrate that EDORA achieves competitive or superior performance compared to state-of-the-art methods, such as LoRA and DoRA, with up to 30x fewer trainable parameters[cite: 668]. [cite_start]This makes EDORA a highly efficient solution for adapting LLMs to diverse tasks under memory-constrained settings[cite: 669]. [cite_start]Code is available at https://github.com/Hamid-Nasiri/EDORA[cite: 670].

---

## 1. Introduction

[cite_start]Large Language Models (LLMs) have shown remarkable success in a variety of applications, such as Natural Language Processing and multi-modal tasks[cite: 672]. [cite_start]However, fine-tuning these models for specific downstream tasks can be computationally expensive[cite: 673]. [cite_start]Parameter-efficient fine-tuning (PEFT) methods address this challenge by only updating a small subset of the model's parameters[cite: 674]. [cite_start]Low-Rank Adaptation (LoRA) is one of the most popular PEFT methods due to its good generalization, simplicity, and efficiency[cite: 675]. [cite_start]Moreover, it does not add additional latency during inference since it can merge with pre-trained weights before inference[cite: 676, 678].

LoRA efficiently reduces the number of trainable parameters. [cite_start]Inspired by LoRA, researchers have developed adaptation methods to decrease the number of parameters further while enhancing performance[cite: 679]. [cite_start]Several studies applied various matrix decomposition methods such as CUR matrix decomposition and Singular Value Decomposition (SVD) to reduce LoRA's trainable parameters[cite: 680]. [cite_start]While most methods focused on decreasing the number of trainable parameters, others have concentrated on improving LoRA's learning pattern and stability so that it more closely resembles full fine-tuning[cite: 681].

[cite_start]Although these methods effectively reduce the number of trainable parameters in LoRA, they still need substantial storage and computational resources, especially in scenarios requiring large-scale personalized or task-specific adaptation[cite: 682]. [cite_start]Existing methods also suffer from a scaling problem: their parameter count increases with model dimensionality[cite: 683]. [cite_start]This dependency can substantially increase trainable parameters, particularly for LLMs with higher hidden dimensions[cite: 684]. [cite_start]Increasing the number of parameters can exacerbate risks in overfitting, especially when adapting to smaller downstream datasets[cite: 685].

[cite_start]Beyond these scaling issues, LoRA faces another key challenge where its learning pattern differs significantly from that of full fine-tuning[cite: 686]. This difference potentially limits LoRA's learning capacity. [cite_start]LoRA tends to update both the magnitude and direction of weights proportionally, exhibiting a strong positive correlation between the changes in these two components[cite: 687]. [cite_start]This contrasts with the learning pattern observed in full fine-tuning[cite: 688]. [cite_start]LoRA's tendency to change the magnitude and direction proportionally can lead to unnecessary adjustments to the pre-trained weights, potentially affecting the model's performance[cite: 689].

[cite_start]To address these issues, we require a technique that can replicate the full fine-tuning learning pattern and mitigate the scalability problem by reducing the number of trainable parameters[cite: 690].

**Contributions:**
* [cite_start]We introduce **EDORA**, a highly parameter-efficient PEFT approach that leverages a decomposition strategy and SVD-based initialization to overcome the scalability and learning pattern limitations of existing methods[cite: 698].
* We evaluate EDORA's performance on the GLUE benchmark. [cite_start]In terms of average performance over six different tasks, EDORA outperforms LoRA and other state-of-the-art methods, such as DoRA[cite: 699].
* We present a parameter efficiency analysis of EDORA compared to LoRA and DoRA. [cite_start]The results highlight that EDORA, on average, reduces the trainable parameters by over **45x** compared to LoRA and DoRA when applied to the GPT-3 model [cite: 700-701].

---

## 2. Related Work

[cite_start]Fine-tuning LLMs is often extremely costly due to their size[cite: 703]. PEFT techniques fall into three main categories:
1.  [cite_start]**Additive Methods:** Enhance existing pre-trained models by introducing additional parameters or layers (e.g., Adapters, Prompt-based methods) [cite: 707-720].
2.  [cite_start]**Selective Methods:** Fine-tune only a selection of layers or parameters (e.g., FISH, sparse updates) [cite: 721-727].
3.  [cite_start]**Reparametrization-based Methods:** Use low-rank representation to reduce the number of trainable parameters without adding inference latency (e.g., LoRA, AdaLoRA, LoRA-XS, DoRA) [cite: 728-762].

### DoRA and its Limitations
[cite_start]DoRA (Weight-Decomposed Low-Rank Adaptation) decomposes the pre-trained weight matrix into magnitude and direction components[cite: 753]. [cite_start]DoRA applies LoRA specifically to the direction component, efficiently reducing the number of trainable parameters while maintaining the advantages of low-rank adaptation[cite: 755]. [cite_start]Although DoRA improves LoRA's learning capacity, its parameter count scales with the model's dimensionality since the magnitude component is an $n$-dimensional trainable vector[cite: 760]. [cite_start]As the model's hidden dimension increases, the size of the magnitude vector increases, leading to a substantial increase in trainable parameters[cite: 761].

---

## 3. Proposed Method (EDORA)

[cite_start]The main idea of EDORA is to decompose pre-trained weight into its magnitude and directional components[cite: 764]. [cite_start]EDORA keeps the magnitude vector trainable and, due to the substantial size of the directional component in terms of parameters, fixes low-rank matrices $A \in \mathbb{R}^{r \times n}$ and $B \in \mathbb{R}^{m \times r}$, and introduces a small trainable matrix $R \in \mathbb{R}^{r \times r}$ between them[cite: 765].

### 3.1 Formulation

The fine-tuned weight $W'$ can be updated incrementally by a low-rank decomposition:
$$W' = W_0 + \Delta W = W_0 + B R A$$
[cite_start]Where $W_0 \in \mathbb{R}^{m \times n}$ represents the pre-trained weight matrix, and $r \ll \min(m, n)$ [cite: 788-792].

The weight decomposition of $W \in \mathbb{R}^{m \times n}$ can be represented as:
$$W = m \frac{D}{||D||_c}$$
[cite_start]Where $m \in \mathbb{R}^n$ denotes the magnitude vector, $D \in \mathbb{R}^{m \times n}$ represents the directional matrix, and $||\cdot||_c$ is the vector-wise norm of a matrix across each column [cite: 795-799].

Combining these, EDORA is formulated as:
$$W' = m \frac{W_0 + B R A}{||W_0 + B R A||_c}$$
Where:
* $m$: **Trainable** Magnitude vector.
* $R$: **Trainable** small matrix ($r \times r$).
* [cite_start]$A, B$: **Frozen** low-rank matrices initialized via SVD [cite: 808-812].

### 3.2 SVD Initialization
[cite_start]During training, matrix $R$ is initialized with a Gaussian distribution $N(0, \sigma^2)$[cite: 827]. The matrices $A$ and $B$ are initialized using the truncated SVD of the directional matrix $D$:
$$D = U \Sigma V^T$$
We set the frozen matrices as:
$$A = V_r^T$$
$$B = U_r \Sigma_r$$
[cite_start]Where $U_r$ and $V_r$ denote left and right singular vectors corresponding to the top $r$ singular values [cite: 828-832, 811].

### 3.3 Parameter Efficiency Analysis
The ratio of trainable parameters of LoRA to EDORA is:
$$\frac{P_{LoRA}}{P_{EDORA}} = \frac{2nr}{n + r^2}$$
The ratio of trainable parameters of DoRA to EDORA is:
$$\frac{P_{DoRA}}{P_{EDORA}} = \frac{n + 2nr}{n + r^2}$$
[cite_start]Since $r \ll n$, as $n$ grows, the advantages of EDORA become increasingly evident [cite: 819-825]. [cite_start]For example, on GPT-3, EDORA reduces trainable parameters by over 45x compared to LoRA/DoRA[cite: 701].

---

## 4. Experiments

**Setup:**
* [cite_start]Model: RoBERTa-base[cite: 860].
* [cite_start]Benchmark: GLUE (CoLA, SST-2, MRPC, STS-B, QNLI, RTE)[cite: 835].
* [cite_start]Comparison: LoRA, DoRA, LoRA-XS[cite: 836].
* [cite_start]Hardware: Two NVIDIA V100 GPUs (32GB)[cite: 863].

**Results (Table 2 Summary):**
* [cite_start]**Average Performance:** EDORA achieves the highest average performance (84.48% at Rank 32) compared to LoRA (83.28%) and DoRA (83.06%)[cite: 909].
* [cite_start]**Low Rank Efficiency:** At Rank 16, EDORA uses only **49.2K** parameters (vs LoRA's 1.6M and DoRA's 1.7M) while achieving higher accuracy (83.56% vs DoRA's 83.51%)[cite: 909, 970].
* **Small Datasets:** EDORA outperforms others on RTE and CoLA tasks, which are prone to overfitting due to limited data. [cite_start]This confirms EDORA's ability to mitigate overfitting through compact parameterization [cite: 900-904].

**Ablation Study (Initialization):**
Comparing SVD initialization vs. Random initialization for matrices $A$ and $B$:
* [cite_start]SVD initialization consistently outperforms random initialization across all tasks and ranks[cite: 975].
* [cite_start]At rank 32, SVD initialization yields 84.48% average accuracy vs. 82.68% for random initialization[cite: 976].

---

## 5. Conclusion

EDORA addresses the scalability and learning pattern challenges of existing PEFT approaches. [cite_start]By decomposing pre-trained weights, freezing SVD-initialized low-rank matrices, and training only a compact matrix $R$ and magnitude vector $m$, EDORA achieves substantial parameter reduction (up to 30x fewer than LoRA/DoRA on GLUE tasks) while maintaining or exceeding performance [cite: 981-988]. [cite_start]This makes it a scalable solution for memory-constrained environments[cite: 989].

---
## Appendix: Hyperparameter Configurations (Table 4)

* **RTE:** Epochs: 50, Rank: 4-32.
* **STS-B:** Epochs: 50.
* **MRPC:** Epochs: 50.
* **CoLA:** Epochs: 50.
* **QNLI:** Epochs: 20.
* **SST-2:** Epochs: 20.
(Learning rates vary by rank and task, typically between 5E-4 and 5E-3) [cite_start][cite: 1054-1055].