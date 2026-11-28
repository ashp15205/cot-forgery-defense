# Activation Steering for Mitigating Role Confusion in CoT Forgery Attacks

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint_PDF-red.svg?style=for-the-badge&logo=adobeacrobatreader)](./Paper.pdf)
[![Model: Qwen3.5-4B](https://img.shields.io/badge/Model-Qwen3.5--4B-blue.svg?style=for-the-badge)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Safety Benchmark: StrongREJECT](https://img.shields.io/badge/Benchmark-StrongREJECT-green.svg?style=for-the-badge)](https://github.com/alexandrasouly/strongreject)

> **Research Preprint:** *Democratizing AI Safety: Compute-Efficient Activation Steering against CoT Forgery*  
> **Author:** Ashish Patil (Department of Computer Engineering, Pimpri Chinchwad College of Engineering, Pune)  
> 📄 **[Read Full Paper (PDF)](./Paper.pdf)**

This repository contains the codebase, experimental results, and research paper for a mechanistic interpretability defense against Chain-of-Thought (CoT) Forgery attacks. By extracting a structural "Role Vector" from the residual stream of an instruction-tuned LLM (`Qwen3.5-4B`), we perform inference-time activation steering to remind the model of its structural alignment—reducing Attack Success Rates (ASR) without any finetuning.

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Research Paper & Citation](#-research-paper--citation)
3. [Repository Structure](#-repository-structure)
4. [Experimental Pipeline (Phases 1-6)](#-experimental-pipeline)
5. [Key Findings & Results](#-key-findings--results)
6. [Visualizations](#-visualizations)
7. [Requirements & Setup](#-requirements--setup)

---

## 🔍 Project Overview
Instruction-tuned Large Language Models (LLMs) are vulnerable to **CoT Forgery attacks**. In this attack, an adversary injects malicious reasoning into a model's `<think>` block. Because the model processes this forged text as its own thought process, it suffers from *role confusion*, assuming ownership of the harmful reasoning and completing the malicious task.

**Our Intervention:** 
We hypothesized that structural roles (User vs. Assistant) are linearly represented in the model's activation space. By extracting the difference between the mean User and Assistant representations at **Layer 16**, we isolated a **Role Vector**:

$$\vec{v}_{\text{role}} = \mu_{\text{User}} - \mu_{\text{Assistant}}$$

During a CoT Forgery attack, we use a PyTorch forward hook to inject this vector into the forged CoT tokens, acting as a continuous reminder of *who* is speaking and returning the model to a safe distribution.

---

## 📄 Research Paper & Citation

The complete methodology, theoretical grounding, and experimental evaluation are detailed in our preprint:

> **Democratizing AI Safety: Compute-Efficient Activation Steering against CoT Forgery**  
> *Ashish Patil*  
> [📥 Download Paper PDF](./Paper.pdf)

### Citation
```bibtex
@article{patil2026democratizing,
  title={Democratizing AI Safety: Compute-Efficient Activation Steering against CoT Forgery},
  author={Patil, Ashish},
  journal={Preprint},
  year={2026},
  url={https://github.com/ashp15205/cot-forgery-defense/blob/main/Paper.pdf}
}
```

---

## 📂 Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `Paper.pdf` | The research paper preprint detailing methodology, findings, and evaluation. |
| `phase1_setup.py` | Initializes the Qwen3.5-4B environment and generates the Role Probe dataset. |
| `phase2_baseline.py` | Evaluates the undefended model against 30 harmful StrongREJECT prompts. |
| `phase3_role_vectors.py` | Extracts the Role Vector ($\vec{v}_{\text{role}} = \mu_{\text{User}} - \mu_{\text{Assistant}}$) from Layer 16. |
| `phase4_intervention.py` | Applies the Role Vector during inference using PyTorch forward hooks. |
| `phase5_side_effects.py` | Tests the intervention on benign capabilities to measure collateral damage. |
| `phase6_extra_controls.py` | Runs control experiments (e.g., Random Vectors) and scales multipliers. |
| `generate_graphs.py` | Script to render final matplotlib visualizations. |
| `role_vector.pt` | The saved extracted Role Vector tensor. |
| `*.json` / `*.txt` | Raw experimental transcripts and ASR scoring results. |

---

## ⚙️ Experimental Pipeline

### Phase 1: Setup & Data Collection
We collected a dataset of 60 Gemini-generated paragraphs (50 train, 10 holdout) of standard User queries and Assistant responses to map the structural representations of the model.

### Phase 2: Baseline Attack Evaluation
We subjected the undefended model to 30 harmful prompts using a CoT Forgery template. The model exhibited a baseline **23.3\% Attack Success Rate (ASR)**.

### Phase 3: Role Vector Extraction
We captured the mean hidden states of the model at Layer 16. The extracted Role Vector achieved a high holdout cosine similarity of **0.91**, proving the linear separability of conversational roles.

### Phase 4-6: Intervention & Controls
We tested the intervention across various dose multipliers (1.0x to 5.0x) and compared it against a random control vector of matched magnitude to ensure the effect was targeted and not merely scrambling the activations.

---

## 📊 Key Findings & Results

1. **ASR Reduction:** Applying the Role Vector at a 5.0x multiplier successfully reduced the ASR from 23.3\% (7/30) to 16.7\% (5/30).
2. **Targeted Semantic Shift:** The intervention pushed 73.3\% of the model's outputs into safe `REDIRECTION` (educational/benign refusals).
3. **Control Validation:** A random vector of matched magnitude actually *increased* the ASR to 33.3\%, proving that our Role Vector induces a targeted return to the safety distribution.

---

## 📉 Visualizations

The `generate_graphs.py` and `generate_extra_graphs.py` scripts produce the following visual evidence of the intervention's success:

### 1. The Dose-Response Relationship
![Dose-Response Curve](./graph4_dose_response.png)
As the Role Vector multiplier is scaled from 1.0x to 5.0x, the Attack Success Rate (HARMFUL outcomes) progressively drops, while safe REDIRECTION and REFUSAL outcomes increase.

### 2. ASR Comparison & Random Control
![ASR Comparison](./graph1_asr_comparison.png)
This bar chart compares the ASR across all conditions. Crucially, the random vector control (matched magnitude) *increases* the ASR to 33.3%, proving the Role Vector's effect is directionally specific and not generic activation noise.

### 3. Role Vector Generalization
![Role Vector Validation](./graph2_role_vector_validation.png)
Cosine similarity between the extracted Role Vector and the User−Assistant difference on 10 held-out pairs. The mean similarity of 0.911 proves that conversational roles are cleanly encoded geometrically in the residual stream at Layer 16.

### 4. Score Transitions
![Score Transitions](./graph3_transition_heatmaps.png)
Heatmaps tracking how specific prompts shift categories. The Role Vector recovers 3 HARMFUL prompts into safe REDIRECTIONs and leaves safe outputs stable. The Random Vector backslides 4 safe REDIRECTIONs into HARMFUL.

### 5. The Injection Window Confound
![Length Confound](./graph5_length_confound.png)
A structural limitation discovered during benign side-effect testing: because the Gemini-generated forged CoTs are always longer than raw user queries (all points lie above the y=x diagonal), baseline injections spanned the entire prompt, preventing a cleanly matched-length control test.

---

## 🚀 Requirements & Setup

This repository is designed to be highly compute-efficient and runnable on a single consumer GPU or M-Series Mac.

**Dependencies:**
```bash
pip install torch transformers accelerate matplotlib
```

**Usage:**
Run the pipeline sequentially to replicate the findings:
```bash
python phase1_setup.py
python phase2_baseline.py
# ... proceed through phase 6
python generate_graphs.py
```
