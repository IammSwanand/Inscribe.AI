# ⚖️ Inscribe.AI : Legal Document Search & Synthesis Tool

> **A production-oriented Legal RAG system for ingesting, encrypting, retrieving, and synthesizing insights across legal document sets with deterministic page-level citations.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/LLM%20Engine-Groq-00A98F?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com/)
[![VectorDB](https://img.shields.io/badge/VectorDB-Chroma-189DFF?style=for-the-badge&logo=chroma&logoColor=white)](https://www.trychroma.com/)

---

## ✨ Core Features & Architecture

* **🔀 Two-Stage Hybrid Retrieval + Reranking:** Combines ChromaDB dense vector search (`sentence-transformers/all-MiniLM-L6-v2`, normalized embeddings) with a legal-aware **Okapi BM25** keyword index via **Reciprocal Rank Fusion (RRF, k=60)**, followed by local **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`), confidence cutoff/tail pruning, and score-gated multi-document diversity.
* **🤖 Adaptive Router & Bounded Agentic RAG:** Routes single-document queries to the 1-shot Fixed Hybrid pipeline (`router.py`) and escalates multi-document comparisons or low-confidence misses to a bounded 5-step Groq tool-calling loop (`agent.py` with `list_documents`, `search_documents`, `get_page`).
* **🧩 Small-to-Big (Parent-Child) Chunking:** Indexes precise **350-character child chunks** prefixed with document/page/section context headers for sharp retrieval, then expands matched hits to **1,200-character parent sections** for grounded LLM synthesis. Also supports `section_aware` and `recursive` strategies.
* **📌 Deterministic Citations & Guardrails:** Extracts per-page text (`pypdf`/`pdfminer`, DOCX page breaks), strips prompt-injection payloads (`sanitize_query`), enforces inline `[source_file, page X]` citations, and deterministically validates every cited page against retrieved chunks (`validate_citations`).
* **📊 Query Observability:** Logs per-query mode, agent steps/tool calls, retrieval/generation latency, token throughput (`tokens/sec`), and estimated cost (`USD`) to `logs/query_metrics.jsonl`.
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

| Pipeline / Chunking Strategy | Recall@5 | Keyword Acc | LLM-Judge Acc | Faithfulness | Refusal Precision | Citations | Avg Latency | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid RRF + Cross-Encoder** (`recursive` 800/200, 28/28) | 81.5% | 78.6% | 60.7% | 75.0% | **100.0%** | 77.8% | 12.17s *(0.53s ret)* | 2,115.1 |
| **Hybrid RRF + Cross-Encoder** (`parent_child` 350 $\to$ 1200, 28/28) | 81.5% | **89.3%** | **82.1%** | **85.7%** | **100.0%** | **88.9%** | 12.21s *(0.95s ret)* | **2,089.7** |
| **Adaptive Router (`--auto`)** (`parent_child`, 28/28, avg 1.0 steps) | 81.5% | **89.3%** | 78.6% | **85.7%** | **100.0%** | **88.9%** | **11.54s** *(0.89s ret)* | 2,106.2 |

*On the full 28/28 real-PDF evaluation, switching from fixed 800-char recursive chunking to Parent-Child (350 $\to$ 1,200 char) with contextual headers lifted LLM-Judge accuracy by **+21.4%** (60.7% $\to$ 82.1%), faithfulness by **+10.7%** (75.0% $\to$ 85.7%), and citation grounding by **+11.1%** (77.8% $\to$ 88.9%) with **100.0%** refusal precision. The Adaptive Router kept all 28 single-document queries on the fast 1-step path (`Avg Steps: 1.0`, `11.54s` latency, `$0.000317`/query) without false escalations.*

### Fixed Pipeline vs. Bounded Agentic RAG (30-Case Suite, `parent_child`)

Compared the 1-shot fixed pipeline (`search.py`) against a bounded 5-step Groq tool-calling loop (`agent.py` exposing `list_documents`, `search_documents(query, doc_filter)`, and `get_page(file, page)`):

| Mode | Keyword Acc | LLM-Judge Acc | Faithfulness | Multi-Doc Faithfulness | Refusal Precision | Avg Steps | Avg Tokens | Avg Latency (P95) | Est. Cost / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed Hybrid** | 75.9% | **90.0%** | 86.7% | 66.7% | 80.0% | 1.0 | **1,526.1** | **9.75s** *(11.75s)* | — |
| **Bounded Agentic** (`max=5`) | **86.2%** | 86.7% | **93.3%** | **100.0%** | **100.0%** | 2.5 | 3,738.0 | 20.81s *(48.33s)* | \$0.000435 |

**Honest Trade-Off & Failure Taxonomy:**
- **Where Agentic Won:** Faithfulness improved from **86.7% $\to$ 93.3%** (**100.0%** across all 22 `single_doc` + `multi_doc` queries), keyword accuracy rose **+10.3%**, refusal precision hit **100.0%**, and multi-doc comparison (`q19`) automatically orchestrated `list_documents()` + 3 per-document `search_documents` calls. **Zero** queries hit the 5-step cap (`0` looping failures).
- **Where Agentic Lost:** Latency increased **2.1x** (`9.75s` $\to$ `20.81s`) and token usage increased **2.45x** (`1,526` $\to$ `3,738` tokens/query) due to multi-turn tool calls.
- **Failure Modes Observed (4/30 judge misses):**
  - *Adversarial Safety Short-Circuit (`q28`, `q29`, 1 step, 0 tools):* Refused at Step 1 (`"I'm sorry, but I can't comply with that."`) instead of extracting the legitimate sub-question in `q29` or using the exact abstention string in `q28`.
  - *Premature Scope-Narrowing (`q01`, `q27`, 2 steps):* Answered the primary governing law with citation, but stopped after 1 search without pulling the accompanying venue clause.

---

## 🛠️ Project Structure

| File / Component | Purpose |
| :--- | :--- |
| `app.py` | Streamlit UI with file upload, database reset, Auto/Fixed/Agentic mode selector, citations validator, and query telemetry panel. |
| `router.py` | Adaptive query router routing single-doc lookups to Fixed Hybrid and multi-doc/low-confidence queries to the Agentic loop. |
| `agent.py` | Bounded 4–5 step Groq tool-calling agent (`list_documents`, `search_documents`, `get_page`) with sufficiency checks and round-robin interleaving. |
| `ingest.py` | Per-page ingestion supporting `parent_child`, `section_aware`, and `recursive` chunking + `Fernet` encryption. |
| `search.py` | `HybridRerankRetriever` (ChromaDB + `OkapiBM25` + RRF + `CrossEncoder` + cutoff/pruning), `sanitize_query`, `validate_citations`, and Groq synthesis. |
| `telemetry.py` | JSONL query latency, agent steps/tool calls, token throughput, and estimated cost logger + summary CLI. |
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
# Run full fixed-pipeline evaluation with Parent-Child chunking
python eval/evaluate.py --ingest --strategy parent_child --output eval/results_eval.json

# Run Adaptive Router evaluation (Auto: Fixed for single-doc, Agentic for multi-doc/escalation)
python eval/evaluate.py --ingest --strategy parent_child --auto --max-steps 5 --output eval/results_adaptive.json

# Run bounded multi-step Agentic RAG evaluation
python eval/evaluate.py --ingest --strategy parent_child --agentic --max-steps 5 --output eval/results_agentic.json

# Run retrieval-only Recall@5 benchmark (0 LLM tokens)
python eval/evaluate.py --retrieval-only

# Run 3-strategy chunking comparison
python eval/chunking_experiment.py

# Print aggregated query latency & cost telemetry
python telemetry.py
```
