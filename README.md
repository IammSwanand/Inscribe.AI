# ⚖️ Inscribe.AI : Legal Document Search & Synthesis Tool

> **A production-oriented Legal RAG system for ingesting, encrypting, retrieving, and synthesizing insights across legal document sets with deterministic page-level citations.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/LLM%20Engine-Groq-00A98F?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com/)
[![VectorDB](https://img.shields.io/badge/VectorDB-Chroma-189DFF?style=for-the-badge&logo=chroma&logoColor=white)](https://www.trychroma.com/)

---

## ✨ Core Features & Architecture

* **🔀 Two-Stage Hybrid Retrieval + Reranking:** Combines ChromaDB dense vector search (`sentence-transformers/all-MiniLM-L6-v2`, normalized embeddings) with a legal-aware **Okapi BM25** keyword index via **Reciprocal Rank Fusion (RRF, k=60)**, followed by local **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and score-gated multi-document diversity.
* **🧩 Small-to-Big (Parent-Child) Chunking:** Indexes precise **350-character child chunks** prefixed with document/page/section context headers for sharp retrieval, then expands matched hits to **1,200-character parent sections** for grounded LLM synthesis. Also supports `section_aware` and `recursive` strategies.
* **📌 Deterministic Page-Level Citations:** Extracts per-page text (`pypdf` + `pdfminer` fallback for PDFs, page-break detection for DOCX) and enforces inline `[source_file, page X]` citations backed by a verified sources expander in the UI.
* **📊 Query Observability:** Logs per-query retrieval latency, generation latency, token throughput (`tokens/sec`), and estimated cost (`USD`) to `logs/query_metrics.jsonl`.
* **🔒 Encryption & 7-Day Lifecycle Management:** Encrypts uploaded raw files with `Fernet` and runs a scheduled background purge (`scheduler.py`) removing ChromaDB chunks older than 7 days.

---

## 📊 Benchmark Results (30-Case Legal Evaluation Suite)

Evaluated on [eval/test_cases.json](eval/test_cases.json) across single-document lookup, multi-document comparison, unanswerable refusal, and adversarial prompt-injection cases:

| Pipeline / Chunking Strategy | Recall@5 | LLM-Judge Accuracy | Faithfulness | Refusal Precision | Citation Grounding | Avg Latency | Avg Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`MultiQuery` + `LLMChainExtractor`, `recursive` 800/200) | 91.7% | — *(72.4% kw)* | — | **100.0%** | 72.7% | 35.10s | — |
| **Hybrid RRF + Cross-Encoder** (`recursive` 800/200) | 95.8% | 86.7% | **96.7%** | **100.0%** | **100.0%** | **7.12s** | 0.431s |
| **Hybrid RRF + Cross-Encoder** (`section_aware`) | 95.8% | 86.7% | 90.0% | **100.0%** | **100.0%** | 7.28s | — |
| **Hybrid RRF + Cross-Encoder** (`parent_child` 350 $\to$ 1200) | **100.0%** | **90.0%** | 86.7% | 80.0%* | **100.0%** | 9.75s | **0.285s** |

*\*In `parent_child`, `q23` refused correctly in natural language ("No. The NDA text provided does not identify...") rather than the literal string `"Not found in the documents."`; normalized negative-refusal detection was subsequently added to `eval/evaluate.py`.*

**Key Wins:**
- **Retrieval Recall@5:** Improved from **91.7% $\to$ 100.0%** (+8.3%) via BM25+Vector RRF, Cross-Encoder reranking, and Parent-Child chunking.
- **Query Latency:** Cut average end-to-end latency from **35.10s $\to$ 7.12s–9.75s** (**~3.6x–4.9x faster**), with hybrid retrieval + reranking completing in **0.29s–0.43s**.
- **Citation Grounding:** Improved from **72.7% $\to$ 100.0%**.

### Real-World Multi-Page PDF Stress Test (28 Queries, 61 Pages — Aggregate Metrics Only)

To validate generalization beyond synthetic contracts, the pipeline was also benchmarked locally on a private corpus of two multi-page legal PDFs (61 pages total, 425 indexed chunks; source documents and logs excluded from Git):

| Pipeline / Chunking Strategy | Recall@5 | Keyword Acc | LLM-Judge Acc | Faithfulness | Refusal Precision | Citations | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid RRF + Cross-Encoder** (`recursive` 800/200, 28/28) | 81.5% | 78.6% | 60.7% | 75.0% | **100.0%** | 77.8% | **12.17s** *(0.53s ret)* |
| **Hybrid RRF + Cross-Encoder** (`parent_child` 350 $\to$ 1200, 28/28) | 81.5% | **89.3%** | **82.1%** | **85.7%** | **100.0%** | **88.9%** | 12.21s *(0.95s ret)* |

*On the full 28/28 real-PDF evaluation, switching from fixed 800-char recursive chunking to Parent-Child (350 $\to$ 1,200 char) with contextual headers lifted LLM-Judge accuracy by **+21.4%** (60.7% $\to$ 82.1%), faithfulness by **+10.7%** (75.0% $\to$ 85.7%), and citation grounding by **+11.1%** (77.8% $\to$ 88.9%) with **100.0%** refusal precision.*

---

## 🛠️ Project Structure

| File / Component | Purpose |
| :--- | :--- |
| `app.py` | Streamlit UI with file upload, database reset, citations expander, and query telemetry panel. |
| `ingest.py` | Per-page ingestion supporting `parent_child`, `section_aware`, and `recursive` chunking + `Fernet` encryption. |
| `search.py` | `HybridRerankRetriever` (ChromaDB + `OkapiBM25` + RRF + `CrossEncoder`) and Groq synthesis chain (`openai/gpt-oss-20b`). |
| `telemetry.py` | JSONL query latency, token throughput, and estimated cost logger + summary CLI. |
| `utils.py` | Lazy `Fernet` encryption/decryption and page-aware PDF/DOCX/TXT parsers. |
| `scheduler.py` | Background daemon purging ChromaDB chunks older than 7 days daily at 02:00. |
| `eval/` | Automated RAG evaluation suite (`evaluate.py`, `chunking_experiment.py`, `test_cases.json`, and benchmark snapshots). |

---

## ⚙️ Setup and Installation

### Prerequisites
1. **Python 3.11+**
2. **Groq API Key**

### Installation
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

Create a `.env` file inside `Inscribe.AI/`:
```env
GROQ_API_KEY=your_groq_api_key_here
FERNET_KEY=your_fernet_key_here
# Optional overrides:
# CHROMA_PERSIST_DIR=./chroma_db
# GROQ_MODEL=openai/gpt-oss-20b
# CHUNKING_STRATEGY=parent_child
```
*(Generate a Fernet key anytime via `python fernet.py`.)*

---

## 🚀 Running the App & Benchmarks

### 1. Start the Streamlit UI & Retention Scheduler (separate terminals)
```bash
streamlit run app.py
```
```bash
python scheduler.py
```

### 2. Run the Evaluation Suite
```bash
# Run full evaluation with Parent-Child chunking
python eval/evaluate.py --ingest --strategy parent_child --output eval/results_eval.json

# Run retrieval-only Recall@5 benchmark (0 LLM tokens)
python eval/evaluate.py --retrieval-only

# Run 3-strategy chunking comparison
python eval/chunking_experiment.py

# Print aggregated query latency & cost telemetry
python telemetry.py
```
