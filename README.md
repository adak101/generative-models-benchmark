# Generative Models Benchmark: Question Answering Evaluation

Comparative evaluation of three generative language models on multiple-choice question answering tasks across diverse datasets.

## Overview

This project benchmarks **GPT-2** (124M), **Mistral-7B-Instruct**, and **Falcon-7B-Instruct** using a Negative Log-Likelihood (NLL) scoring approach. Instead of generating free-form text, we measure how likely each model considers each answer option, selecting the one with the highest probability.

## Models

| Model | Parameters | Year | Quantization |
|-------|-----------|------|-------------|
| GPT-2 | 124M | 2019 | — |
| Mistral-7B-Instruct | 7B | 2023 | 4-bit |
| Falcon-7B-Instruct | 7B | 2023 | 4-bit |

## Datasets

| Dataset | Task | Classes | Samples |
|---------|------|---------|---------|
| **Iris** | Species classification from petal/sepal measurements | 3 | 150 |
| **Adult** | Income prediction (≤50K / >50K) from demographics | 2 | 300 |
| **SQuAD-MCQ** | Reading comprehension with context | 4 | 80 |

All datasets are preprocessed into a unified JSONL format with missing value handling, text normalization, and distractor generation (for SQuAD).

## Results

| Model | Iris | Adult | SQuAD | Average |
|-------|------|-------|-------|---------|
| GPT-2 | 33.3% | 28.0% | 17.5% | 26.3% |
| **Mistral-7B** | **58.7%** | **78.0%** | **97.5%** | **78.1%** |
| Falcon-7B | 33.3% | 25.0% | 23.8% | 27.4% |
| *Baseline (random)* | *33.3%* | *50.0%* | *25.0%* | *—* |

### Key findings

- **Instruction tuning quality matters more than model size** — Falcon-7B performed at random-guess level despite having the same parameter count as Mistral-7B
- **Mistral-7B-Instruct** dominated across all tasks, achieving near-perfect accuracy on SQuAD (97.5%)
- **Context availability helps** — all models performed relatively better on SQuAD where relevant context was provided in the prompt

## Method

1. Each question is formatted as a prompt with answer options
2. For each option, the model computes the NLL of that continuation
3. The answer with the lowest NLL (= highest probability) is selected
4. Accuracy is calculated as the percentage of correct predictions

This approach leverages the generative nature of the models without requiring full text generation, ensuring deterministic and reproducible results.

## Project structure

```
├── modele_generatywne_qa.ipynb   # Main experiment notebook (Colab GPU)
├── data/                          # Preprocessed datasets (JSONL)
│   ├── iris_qa.jsonl
│   ├── adult_qa.jsonl
│   └── squad_mcq.jsonl
├── results/                       # Output metrics
│   ├── all_models_results.csv
│   └── all_models_results.json
└── Raport_Modele_Generatywne.pdf  # Full report (Polish)
```

## How to run

The notebook is designed for **Google Colab** with GPU runtime (T4 or better recommended for 7B models).

```bash
pip install transformers accelerate bitsandbytes datasets sentencepiece scikit-learn
```

Then run all cells sequentially. Models are loaded and evaluated one at a time to fit within GPU memory, with cache clearing between models.

## Tech stack

- Python, PyTorch
- HuggingFace Transformers (model loading, tokenization, inference)
- bitsandbytes (4-bit quantization)
- pandas, scikit-learn (data preprocessing)
- matplotlib (visualization)

## Authors

- Adam Waśko
- Szymon Świercz

## References

- Radford, A., et al. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI.
- Jiang, A. Q., et al. (2023). *Mistral 7B.* arXiv:2310.06825.
- Penedo, G., et al. (2023). *The RefinedWeb Dataset for Falcon LLM.* arXiv:2306.01116.
- Rajpurkar, P., et al. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension.* arXiv:1606.05250.
