# 🧠 Contextual RAG with Dual Retrieval & LLM Re-ranking

> 🌐 **Live Demo:** [polilens-rag-advanced.onrender.com](https://polilens-rag-advanced.onrender.com) *(Free tier may take ~30–50s to wake on first load)*

An enterprise-grade **Advanced Retrieval-Augmented Generation (RAG)** pipeline designed to eliminate hallucinations, solve vocabulary mismatch, and maximize context precision. Built on high-performance open-weights models via **Groq**, **ChromaDB**, **HuggingFace SentenceTransformers**, and an interactive **Gradio** interface.

---

## 🌟 Architecture & Key Innovations

Standard (naive) RAG architectures suffer from context fragmentation, poor retrieval precision, and vocabulary mismatch. This system introduces a **four-stage advanced pipeline**:

```mermaid
flowchart TD
    subgraph Offline Ingestion Pipeline
        A[Knowledge Base Docs] --> B[LLM Contextual Splitter]
        B --> C["Chunks (Headline + Summary + Text)"]
        C --> D[SentenceTransformer: all-MiniLM-L6-v2]
        D --> E[(ChromaDB Persistent Store)]
    end

    subgraph Online Query Pipeline
        U[User Question + Chat History] --> Q[Conversational Query Rewriter]
        U --> V1[Dense Vector Query 1: Raw]
        Q --> V2[Dense Vector Query 2: Rewritten]
        V1 & V2 --> RET[Dual Retrieval: Top 20 Candidates]
        RET --> DEDUP[Deduplication & Union]
        DEDUP --> RERANK[LLM Cross-Encoder Re-ranker]
        RERANK --> TOPK[Top 10 High-Precision Context]
        TOPK & U --> GEN[Grounded LLM Generator: gpt-oss-120b]
        GEN --> ANS[Answer + Source Citations]
    end
```

---

## 🚀 Technical Highlights

### 1. 📑 Contextual LLM-Powered Pre-processing & Chunking
Rather than using arbitrary token splits, raw documents undergo **LLM-assisted contextual decomposition**:
- Every chunk contains an automated **headline**, a high-level **summary**, and the **original passage**.
- Solves the classic *lost-in-the-middle* and *isolated chunk* problems by preserving document-level context inside every vector embedding.

### 2. 🔄 Multi-Turn Query Rewriting
- User queries often contain conversational pronouns, ambiguity, or implicit references from prior chat turns.
- An LLM rewrites the query into a self-contained, keyword-rich search prompt optimized for semantic dense retrieval.

### 3. 🎯 Dual Multi-Vector Retrieval
- Executes dense vector searches on **both** the raw user question and the rewritten query simultaneously.
- Merges candidate sets with set deduplication to capture both literal and semantic nuances.

### 4. ⚖️ LLM-Based Cross-Encoder Document Re-ranking
- Vector similarity retrieves broad candidate passages, but cosine distance does not guarantee task-specific relevance.
- A secondary LLM pass acts as a zero-shot cross-encoder re-ranker, evaluating retrieved passages against the question and returning a structured JSON ranking.

### 5. 🛡️ Resilience & Production Engineering
- **Tenacity Exponential Backoff**: Automatic retry mechanism handling API rate-limits and network jitter.
- **Pydantic Data Models**: Enforces strict schema validation for chunking, ranking, and retrieval payloads.
- **Dual-Column UI**: A real-time **Gradio** web interface displaying conversational streaming alongside the exact retrieved context extracts.

---

## 🛠 Tech Stack

| Component | Technology | Rationale |
|---|---|---|
| **LLM Inference** | Groq API (`openai/gpt-oss-120b`) | Ultra-fast token generation for real-time rewriting & re-ranking |
| **Vector Database** | ChromaDB (`chromadb.PersistentClient`) | Embedded, persistent vector index with zero external infra dependencies |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Lightweight (80MB), fast local embeddings with 384-dim semantic space |
| **Data Validation** | Pydantic v2 | Type safety and schema enforcement |
| **Resilience** | Tenacity | Exponential backoff for API robustness |
| **Frontend** | Gradio | Modern, interactive dual-panel conversational UI |
| **Package Manager** | `uv` | Deterministic, ultra-fast Python package resolution |

---

## 📁 Repository Structure

```
├── implementation/
│   ├── __init__.py
│   ├── answer.py          # Query rewriting, dual retrieval, LLM re-ranking & synthesis
│   └── ingest.py          # Contextual LLM document chunking & ChromaDB embedding builder
├── knowledge-base/        # Multi-domain markdown documentation
│   ├── company/           # Corporate overviews, culture & policies
│   ├── contracts/         # Terms of service & contract agreements
│   ├── employees/         # Staff profiles & handbook
│   └── products/          # Technical product specifications
├── app.py                 # Gradio interactive web interface
├── pyproject.toml         # Dependency specifications
├── uv.lock                # Pinned lockfile for full reproducibility
├── .env.example           # Environment template
└── README.md
```

---

## ⚡ Quickstart Guide

### 1. Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A free [Groq API Key](https://console.groq.com)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/contextual-rag-advanced.git
cd contextual-rag-advanced

# Install dependencies using uv
uv sync
```

### 3. Configure API Key
Create a `.env` file from the template:
```bash
cp .env.example .env
```
Add your Groq API key:
```env
GROQ_API_KEY="your_groq_api_key_here"
```

### 4. Build Vector Index (One-Time Ingestion)
```bash
uv run python implementation/ingest.py
```

### 5. Launch the Web UI
```bash
uv run python app.py
```
Open your browser at `http://127.0.0.1:7860`.

---

## 📊 Retrieval Evaluation Benchmark (12 Queries)

Evaluated via `eval.py` across 12 direct and multi-turn conversational queries over the 76-document / 970-chunk ChromaDB index (`all-MiniLM-L6-v2`):

| Pipeline | Top-1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|
| **Baseline** (Single-Query Vector Search, $K=10$) | 75.0% (9/12) | 83.3% (10/12) | 91.7% (11/12) | 0.792 |
| **PoliLens Advanced** (Rewrite + Dual Retrieval + LLM Re-Ranker) | 75.0% (9/12) | **91.7% (11/12)** | 91.7% (11/12) | **0.806** |

> On multi-turn follow-ups with implicit pronouns (e.g., *"What did her 2021 performance review say about remote work?"*), the baseline missed the source completely while the rewrite + re-ranking pipeline retrieved it at Rank 3.

---

## 📊 Sample Retrieval Walkthrough

```
User Query: "What insurance coverage does Carllm provide and how is it priced?"
  │
  ├─► [Query Rewriter] ──► "PoliLens Carllm auto insurance coverage plans tiers and pricing structure"
  │
  ├─► [Dual Retrieval] ──► Fetches 20 candidates (Raw) + 20 candidates (Rewritten)
  │                         └── Deduplicated into 28 unique chunks
  │
  ├─► [LLM Re-ranker]  ──► Re-evaluates 28 chunks against the query
  │                         └── Returns top 10 ranked chunks
  │
  └─► [Grounded Synthesis] ──► Produces complete answer with explicit source metadata
```

---

## 📜 License
MIT License. Open source and free for educational and commercial use.
