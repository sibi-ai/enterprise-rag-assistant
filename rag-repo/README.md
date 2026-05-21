# Enterprise RAG Assistant

> **Paper:** *Small Language Models + RAG + Tools: A Practical Blueprint for Enterprise-Ready AI Assistants Under a $100/Month Budget*
> **Author:** Haseeb Ahmad | **DOI:** [10.5281/zenodo.17195112](https://doi.org/10.5281/zenodo.17195112)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## Overview

This repository contains the **full implementation** of the RAG system described in the paper. It combines:

- 🔍 **Hybrid Retrieval** — BM25 sparse + FAISS dense, union top-k=50
- ⚡ **Cross-Encoder Reranking** — top-50 → top-6 refined passages
- 🤖 **SLM Integration** — Llama-3.1-8B / Phi-3 / Qwen-2.5 via vLLM
- 🛠 **Tool Use** — KB search, ticket creation, subscription lookup
- 🛡 **Guardrails** — content policy, jailbreak filters, grounding enforcement
- 📊 **Evaluation Harness** — faithfulness, context relevancy, answer relevancy, Recall@k

**Target cost:** < $100/month for small/medium enterprise deployments.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│              Orchestrator (FastAPI)          │
│                                             │
│  ┌──────────┐    ┌──────────┐               │
│  │  BM25    │    │  FAISS   │  Hybrid       │
│  │ Retrieval│ +  │  Dense   │  top-k=50     │
│  └──────────┘    └──────────┘               │
│         │              │                    │
│         └──────┬───────┘                    │
│                ▼                            │
│       Cross-Encoder Reranker                │
│           top-m=6                           │
│                │                            │
│                ▼                            │
│        SLM Prompt Builder                   │
│     (context + citations + self-check)      │
│                │                            │
│                ▼                            │
│     vLLM Server (Llama-3.1-8B-Instruct)    │
│                │                            │
│                ▼                            │
│       Answer + Citations + Tools            │
└─────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/sibi-ai/enterprise-rag-assistant
cd enterprise-rag-assistant
pip install -r requirements.txt
```

### 2. Run the demo (no LLM required)

```bash
python demo.py
```

This ingests sample documents, runs hybrid retrieval + reranking, and prints top passages for 4 test questions.

### 3. Start the API server

```bash
cd src
uvicorn orchestrator:app --host 0.0.0.0 --port 8080 --reload
```

### 4. Connect vLLM (optional — for full answer generation)

```bash
# Start vLLM with Llama-3.1-8B
pip install vllm
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --port 8000

# Set env variable
export VLLM_URL=http://localhost:8000/v1/chat/completions
export VLLM_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

---

## API Usage

### Ingest documents

```bash
curl -X POST http://localhost:8080/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "text": "Our Pro plan costs $49/month with unlimited API calls.",
        "source": "Pricing FAQ",
        "url": "https://example.com/pricing",
        "section": "Billing"
      }
    ]
  }'
```

### Query

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How much is the Pro plan?", "use_tools": false}'
```

**Response:**
```json
{
  "answer": "The Pro plan costs $49/month [Source: Pricing FAQ].",
  "citations": [{"source": "Pricing FAQ", "url": "https://example.com/pricing", "section": "Billing"}],
  "faithfulness_score": 0.0,
  "latency_ms": 312.4,
  "tool_calls": []
}
```

---

## Evaluation

```bash
# Run offline evaluation on test set
python src/evaluate.py \
  --test-file data/test_samples.json \
  --index-path index/ \
  --output eval_report.json
```

**Metrics reported:**

| Metric | Description |
|---|---|
| **Faithfulness** | Answer grounded in retrieved context |
| **Context Relevancy** | Retrieved passages match the question |
| **Answer Relevancy** | Answer addresses the question |
| **Recall@k** | Fraction of relevant docs retrieved |

---

## Project Structure

```
enterprise-rag-assistant/
├── src/
│   ├── rag_pipeline.py      # Hybrid retrieval + reranking + chunking
│   ├── orchestrator.py      # FastAPI server + tool execution + guardrails
│   └── evaluate.py          # Offline evaluation harness
├── data/
│   └── test_samples.json    # Sample labeled QA pairs
├── demo.py                  # Quick end-to-end demo
├── requirements.txt
└── README.md
```

---

## Supported SLMs

| Model | Size | Best For |
|---|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` | 8B | General enterprise tasks |
| `microsoft/Phi-3-mini-4k-instruct` | 3.8B | Edge / low-resource |
| `Qwen/Qwen2.5-7B-Instruct` | 7B | Multilingual tasks |

---

## Citation

If you use this code, please cite the paper:

```bibtex
@article{ahmad2025slmrag,
  title   = {Small Language Models + RAG + Tools: A Practical Blueprint for
             Enterprise-Ready AI Assistants Under a \$100/Month Budget},
  author  = {Ahmad, Haseeb},
  year    = {2025},
  doi     = {10.5281/zenodo.17195112},
  url     = {https://doi.org/10.5281/zenodo.17195112}
}
```

---

## Author

**Haseeb Ahmad** — Independent ML/NLP Researcher
- 🤗 [huggingface.co/sibi-ai](https://huggingface.co/sibi-ai)
- 📊 [kaggle.com/hasib007](https://kaggle.com/hasib007) — Kaggle Expert, 2× Bronze Medalist
- 💼 [linkedin.com/in/hasib007](https://linkedin.com/in/hasib007)
- 📧 haseb_ahmad@yahoo.com
