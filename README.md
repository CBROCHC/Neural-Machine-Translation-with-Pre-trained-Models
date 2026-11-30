# Neural Machine Translation with Pre-trained Models: NLLB & LLaMA-2 + LoRA

> A hands-on self-learning project exploring how modern pre-trained models translate text, how far they get **out of the box**, and how much **parameter-efficient fine-tuning (LoRA)** improves them on a domain-specific dataset.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-DL%20framework-ee4c2c.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers%20%7C%20PEFT-yellow.svg)
![Status](https://img.shields.io/badge/status-in%20progress-orange.svg)

---

## Table of Contents

1. [Overview](#overview)
2. [Learning Goals](#learning-goals)
3. [Background: Concepts Applied](#background-concepts-applied)
4. [Experimental Design](#experimental-design)
5. [Repository Structure](#repository-structure)
6. [Getting Started](#getting-started)
7. [Results](#results)
8. [Extensions](#extensions)
9. [Limitations](#limitations)
10. [Key Takeaways](#key-takeaways)
11. [References](#references)

---

## Overview

This project applies **pre-trained neural translation models** to a translation task of my choice, selected from the HuggingFace Hub. It was developed as the practical component of a university *Machine Translation* course (DSIC, Universitat Politècnica de València), but it is structured as a self-contained learning project: every experiment is reproducible, evaluated with standard metrics, and documented.

The work compares two very different families of models on the same data:

| Family | Architecture | Representative model | Adaptation strategy |
|---|---|---|---|
| **Dedicated multilingual NMT** | Encoder–decoder Transformer | NLLB (No Language Left Behind) | Zero-shot baseline → LoRA fine-tuning |
| **General-purpose LLM** | Decoder-only Transformer | LLaMA-2 | 1-shot in-context learning → LoRA fine-tuning |

On top of these four core experiments, the project adds an **alternative pre-trained model** and a set of **extensions** (training/inference hyperparameters, additional PEFT methods, extra evaluation metrics).

**Dataset:** `<dataset-name>` (HuggingFace) — language pair: `<source> → <target>`
*(replace with your selected dataset and link)*

---

## Learning Goals

- Understand the practical difference between **encoder–decoder NMT** and **decoder-only LLMs** applied to translation.
- Learn to run **baseline inference** with pre-trained checkpoints via the HuggingFace `transformers` library.
- Apply **LoRA** (Low-Rank Adaptation) through the HuggingFace `peft` library and measure its impact on translation quality.
- Understand **in-context learning** (few-shot prompting) as an adaptation mechanism that requires no gradient updates.
- Evaluate translation quality with both a **lexical metric (BLEU)** and a **neural metric (COMET)**, and understand why they can disagree.
- Work within **realistic compute constraints** (limited GPU memory, truncated sequences, subsampled data) and document the trade-offs.

---

## Background: Concepts Applied

A short summary of the theory behind each component of the project.

### Pre-trained translation models

- **NLLB** is a massively multilingual encoder–decoder Transformer from Meta, trained to translate directly between 200+ languages without pivoting through English. Language tags tell the model which target language to generate.
- **LLaMA-2** is a decoder-only causal language model. Translation emerges as an *instruction-following* behavior: the model is prompted with the task and (optionally) demonstration examples, then completes the text.

### Adaptation strategies

- **In-context learning (ICL):** a handful of source–target example pairs are placed in the prompt. No weights are updated. This project uses **1-shot** prompting for LLaMA-2.
- **LoRA (Low-Rank Adaptation):** the pre-trained weight matrices `W₀` are frozen, and the update is parameterized as a low-rank product, `h = W₀x + BAx`, with `B ∈ ℝ^(d×r)`, `A ∈ ℝ^(r×k)` and rank `r ≪ min(d, k)`. This cuts the number of trainable parameters by orders of magnitude and adds **no inference latency**, since the matrices can be merged into the base weights.

### Evaluation metrics

- **BLEU** measures n-gram overlap between hypothesis and reference. Fast and standard, but penalizes valid paraphrases equally to errors.
- **COMET** is a learned, embedding-based metric trained on human quality judgments. It correlates better with human evaluation, especially for fluent but lexically different output.

---

## Experimental Design

### Pipeline

```
HuggingFace dataset
        │
        ▼
 Preprocessing (filtering, max-token truncation, train/val/test subsampling)
        │
        ├──► NLLB baseline ─────────────┐
        ├──► NLLB + LoRA ───────────────┤
        ├──► LLaMA-2 1-shot ────────────┼──► Generation ──► BLEU + COMET
        ├──► LLaMA-2 + LoRA ────────────┤
        ├──► Alternative model (+ LoRA) ┤
        └──► Extensions ────────────────┘
```

### Experiment checklist

**Core experiments**

- [ ] NLLB — baseline (zero-shot)
- [ ] NLLB — LoRA fine-tuned
- [ ] LLaMA-2 — 1-shot in-context learning
- [ ] LLaMA-2 — LoRA fine-tuned

**Alternative pre-trained model**

- [ ] `<alternative-model>` — baseline
- [ ] `<alternative-model>` — LoRA fine-tuned

**Extensions** *(mark the ones completed)*

- [ ] Additional alternative pre-trained model
- [ ] Exploration of **training** hyperparameters (learning rate, LoRA rank/alpha, epochs, batch size…)
- [ ] Exploration of **inference** hyperparameters (beam size, sampling, length penalty…)
- [ ] Alternative **PEFT methods** (e.g., QLoRA, DoRA, AdaLoRA, prefix/prompt tuning, adapters)
- [ ] Additional **evaluation measures** (e.g., chrF, TER, BERTScore, MetricX)
- [ ] Custom extension: `<describe>`

### Compute-related setup

To run on limited hardware, the following restrictions are applied (fill in with your actual values):

| Parameter | Value |
|---|---|
| Max source/target tokens | `TBD` |
| Training samples | `TBD` |
| Validation samples | `TBD` |
| Test samples | `TBD` |
| GPU | `TBD` |
| Precision / quantization | `TBD` (e.g., fp16, 4-bit) |

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_nllb_baseline.ipynb
│   ├── 02_nllb_lora.ipynb
│   ├── 03_llama2_1shot.ipynb
│   ├── 04_llama2_lora.ipynb
│   ├── 05_alt_model_baseline.ipynb
│   ├── 06_alt_model_lora.ipynb
│   └── 07_extensions.ipynb
├── results/
│   ├── metrics.csv            # BLEU / COMET per experiment
│   └── translations/          # generated outputs per model
├── report/
│   └── report.pdf             # 4-page write-up
├── requirements.txt
└── README.md
```

*(Adjust names to match your actual files.)*

---

## Getting Started

### Requirements

- Python 3.10+
- A CUDA-capable GPU (fine-tuning and LLM inference are impractical on CPU)
- A HuggingFace account and access token (LLaMA-2 is a gated model that requires accepting Meta's license)

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Typical dependencies:

```
torch
transformers
datasets
peft
accelerate
bitsandbytes
sacrebleu
unbabel-comet
sentencepiece
jupyter
```

### Authentication

```bash
huggingface-cli login
```

### Running the experiments

Launch Jupyter and run the notebooks in numerical order:

```bash
jupyter lab
```

Each notebook is self-contained: it loads the data, runs the model, generates translations, and reports BLEU and COMET.

---

## Results

> Scores on the held-out **test set**. Fill in once experiments are complete. Higher is better for both metrics.

### Core experiments

| Model | Method | BLEU | COMET |
|---|---|---:|---:|
| NLLB | Baseline (zero-shot) | TBD | TBD |
| NLLB | LoRA fine-tuned | TBD | TBD |
| LLaMA-2 | 1-shot ICL | TBD | TBD |
| LLaMA-2 | LoRA fine-tuned | TBD | TBD |

### Alternative model

| Model | Method | BLEU | COMET |
|---|---|---:|---:|
| `<alternative-model>` | Baseline | TBD | TBD |
| `<alternative-model>` | LoRA fine-tuned | TBD | TBD |

### Extensions

| Experiment | Configuration | BLEU | COMET | Other |
|---|---|---:|---:|---|
| TBD | TBD | TBD | TBD | TBD |

*(Optional: add a bar chart comparing baseline vs. LoRA across models.)*

---

## Extensions

Beyond the required experiments, this project explores the following (document each with motivation, setup, and findings):

1. **Training parameters** — how LoRA rank, alpha, learning rate, and number of epochs affect quality and training cost.
2. **Inference parameters** — beam search width, length penalty, and sampling strategies (top-k / top-p) and their effect on BLEU and COMET.
3. **Alternative PEFT methods** — comparing LoRA against other parameter-efficient approaches under identical conditions.
4. **Additional metrics** — complementing BLEU/COMET with other measures to get a fuller picture of quality.

---

## Limitations

- Experiments use **subsampled data and truncated sequences** due to compute limits, so absolute scores may not match those of full-scale training.
- Results come from **a single dataset and language pair**; conclusions may not generalize to other domains or low-resource languages.
- Each configuration is typically run **once**, so differences of a few tenths of a point in BLEU/COMET should not be treated as statistically significant.
- BLEU and COMET are automatic proxies; neither replaces human evaluation.

---

## Key Takeaways

*(Complete after finishing the experiments. Suggested questions to answer:)*

- How much does LoRA improve over the baseline for NLLB vs. LLaMA-2?
- Does the larger decoder-only LLM beat the smaller dedicated NMT model once both are fine-tuned?
- Do BLEU and COMET agree on the ranking of systems? Where do they diverge?
- What is the quality-vs-cost trade-off (trainable parameters, GPU memory, training time)?
- Which extension gave the best return for the least compute?

---

## References

- Costa-jussà, M. R. et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.* Meta AI.
- Touvron, H. et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models.*
- Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Dettmers, T. et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.*
- Liu, S.-Y. et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation.*
- Rei, R. et al. (2020). *COMET: A Neural Framework for MT Evaluation.*
- Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores* (SacreBLEU).
- Iranzo-Sánchez, J. et al. (2020). *Europarl-ST: A Multilingual Corpus for Speech Translation of Parliamentary Debates.*
- Mangrulkar, S. et al. *PEFT: Parameter-Efficient Fine-Tuning* (HuggingFace library).

---

## Author

**`Carlos Broch Cubedo`** — [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-profile>)

## License

Released under the [MIT License](LICENSE). Note that model weights (e.g., LLaMA-2, NLLB) and datasets are subject to their own licenses.
