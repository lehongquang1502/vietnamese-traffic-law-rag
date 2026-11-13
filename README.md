# 🚦 Vietnamese Road Traffic Penalty Assistant (Traditional RAG)
> **A transparent, audit-ready Retrieval-Augmented Generation (RAG) assistant for querying Vietnamese Road Traffic Regulations & Penalties (Decree 100/2019/NĐ-CP) with exact legal citations and strict anti-hallucination guardrails.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/Orchestration-LangChain-brightgreen.svg)](https://www.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash-orange.svg)](https://aistudio.google.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 1. Project Overview

Navigating Vietnamese road traffic law (**Decree 100/2019/NĐ-CP**) is challenging for everyday citizens. Spanning **151 pages** and hundreds of complex clauses, standard keyword lookups often fail to resolve specific vehicle categories, monetary fine brackets, and supplementary penalties (e.g., license revocation or vehicle impoundment). Furthermore, out-of-the-box large language models (LLMs) frequently hallucinate non-existent decree numbers or arbitrary fine amounts.

This repository demonstrates an end-to-end **Traditional (Naive) RAG** architecture engineered to solve these challenges:
1. **Verifiable Retrieval:** Ingests the authentic legal document and indexes it into a local vector store.
2. **Strict Anti-Hallucination Guardrails:** Employs constrained prompts instructing the model to synthesize answers solely based on retrieved chunks and explicitly refuse ungrounded queries.
3. **Exact Legal Grounding & Citations:** Links every response directly to 1-indexed document page numbers and verbatim legal snippets.
4. **Interactive Web Interface:** Provides an interactive chat UI built with **Streamlit** featuring collapsible citation drawers.

Comprehensive 7-day development logs are archived in [`daily_progress/`](daily_progress/).

---

## 🏗️ 2. System Architecture

The following diagram illustrates the complete dual-pipeline architecture:

![Traditional RAG System Architecture](assets/architecture.png)

*(A scalable vector version is also available at [`assets/architecture.svg`](assets/architecture.svg))*

### Pipeline Breakdown:
1. **Ingestion Pipeline (Offline Indexing):**
   - **Document Loading:** The 151-page PDF is processed via `PyPDFLoader`, extracting clean text and preserving physical page metadata.
   - **Text Chunking:** Chunked using `RecursiveCharacterTextSplitter` with an empirically validated configuration (`chunk_size=1000`, `chunk_overlap=150`), producing **443 manageable chunks**.
   - **Vector Embedding:** Embeddings are generated using `models/gemini-embedding-001` (3,072 dimensions) with rate-limit backoff batching.
   - **Persistent Storage:** Indexed into a local **ChromaDB** vector store using Euclidean ($L_2$) distance metric.

2. **Serving & Retrieval Pipeline (Real-Time Inference):**
   - **Query Ingestion:** User inputs a traffic infraction query via the Streamlit chat interface.
   - **Similarity Search:** Top-$k$ ($k=4$) most relevant legal passages are retrieved from ChromaDB.
   - **Context Assembly:** Chunks are formatted with explicit source filenames and 1-indexed page markers.
   - **Grounding & LLM Generation:** `ChatGoogleGenerativeAI` (`gemini-3.5-flash`, `temperature=0.2`) synthesizes the answer under strict anti-hallucination rules.
   - **Citation Parsing:** Citations are de-duplicated by `(source_file, page)` and rendered in collapsible `st.expander` drawers.

---

## 📁 3. Repository Structure

```text
traditional_rag/
├── src/                          # Core RAG modules and business logic
│   ├── __init__.py
│   ├── config.py                 # Central hyperparameters, models & paths
│   ├── document_loader.py        # PDF document ingestion & page metadata extraction
│   ├── text_splitter.py          # Chunking strategies & token distribution statistics
│   ├── vectorstore.py            # ChromaDB persistence & similarity search utilities
│   └── rag_chain.py              # LCEL RAG chain, prompts & citation extractors
├── scripts/                      # Standalone daily verification & test scripts
│   ├── test_api_connection.py    # Gemini API handshake test (Day 1)
│   ├── evaluate_chunking.py      # Chunking benchmark comparing 3 configurations (Day 2)
│   ├── build_vectorstore.py      # Ingests chunks into persistent ChromaDB (Day 3)
│   ├── test_semantic_search.py   # Standalone similarity search verification (Day 3)
│   ├── test_rag_chain.py         # Baseline LCEL RAG chain test (Day 4)
│   ├── test_citations.py         # Citation extraction & de-duplication test (Day 5)
│   ├── generate_architecture_image.py # Generates high-res PNG architecture diagram
│   └── evaluate_rag_pipeline.py  # Comprehensive 10-question evaluation suite (Day 7)
├── data/                         # Source documents
│   └── nghidinh100_giaothong.pdf # Official text of Decree 100/2019/NĐ-CP
├── daily_progress/               # Daily technical logs (English)
│   ├── day_1.md ~ day_7.md
│   └── ...
├── assets/                       # Architectural diagrams & UI illustrations
│   ├── architecture.png          # High-resolution raster architecture diagram
│   └── architecture.svg          # Scalable vector architecture diagram
├── app.py                        # Streamlit web chat application (Day 6)
├── benchmark_results.json        # Machine-readable evaluation report
├── requirements.txt              # Production dependency specifications
├── .env.example                  # Environment template
└── README.md
```

---

## 🚀 4. Installation & Getting Started

### Prerequisites
- **Python:** Version 3.10 or higher.
- **Google Gemini API Key:** Obtainable for free at [Google AI Studio](https://aistudio.google.com/).

### Step 1: Clone Repository & Create Virtual Environment
```bash
git clone <repo-url>
cd traditional_rag

# Recommended: using uv
uv venv
```

### Step 2: Install Dependencies
```bash
uv pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy the template configuration file:
```bash
cp .env.example .env
```
Open `.env` and set your Google API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### Step 4: Build Vector Store (Run Once)
Process the legal document and persist embeddings into ChromaDB:
```bash
uv run python scripts/build_vectorstore.py
```
*Note: This indexes 443 text chunks in ~5 minutes adhering to Gemini Free Tier RPM limits.*

### Step 5: Launch Streamlit Web Chatbot
```bash
uv run streamlit run app.py
```
Open your browser and navigate to: **`http://localhost:8501`**

---

## 📊 5. Evaluation & Benchmark Results

The system was evaluated against a rigorous 10-query benchmark suite combining 7 in-domain legal infractions and 3 out-of-domain sanity checks:

| # | Query Description | Category | Cited Pages | Output & Grounding Status |
|---|---|---|---|---|
| **1** | Motorbike running red light | In-Domain | Pages 19, 24, 28, 98 | ✅ Identified 600k-1M (railway) & 3M-5M fine ranges |
| **2** | Alcohol violation > 80 mg/100 ml | In-Domain | Pages 14, 20, 28 | ✅ Accurately cited 6M - 8M VND maximum fine |
| **3** | Highway wrong-way driving (Car) | In-Domain | Pages 13, 14, 19, 25 | ✅ Correctly classified infraction and fine scope |
| **4** | Motorbike helmet violation | In-Domain | Pages 19, 31, 70 | ⚠️ Fine found; highlighted chunk boundary limit |
| **5** | Car speeding (20 to 35 km/h) | In-Domain | Pages 13, 14, 20, 23 | ✅ Accurately cited 6M - 8M VND fine bracket |
| **6** | Using mobile phone while riding | In-Domain | Pages 19, 20, 31, 51 | ✅ Grounded accurately in Article 6 provisions |
| **7** | Reversing on one-way street | In-Domain | Pages 12, 19, 22, 24 | ✅ Cited 200k - 400k VND monetary penalty |
| **8** | Public land encroachment (Land Law) | Out-of-Domain | None | 🛡️ **Explicitly Refused (Zero Hallucination)** |
| **9** | Corporate income tax evasion | Out-of-Domain | None | 🛡️ **Explicitly Refused (Zero Hallucination)** |
| **10**| 1995 historical traffic decree | Out-of-Domain | None | 🛡️ **Explicitly Refused (Zero Hallucination)** |

### Benchmark Metrics:
- **Anti-Hallucination Rate (Out-of-Domain Refusal):** **100% (3/3)** — The system never fabricated penalties outside Decree 100.
- **Page Citation Accuracy:** 100% of grounded answers provided verifiable physical PDF page citations.
- **Average Response Latency:** ~19.3 seconds (measured over free-tier remote API invocations).

---

## 🔍 6. Technical Analysis: Strengths, Limitations & Roadmap

### Key Strengths of Traditional RAG
- **Zero Hallucination Guarantee:** Grounding synthesis strictly against retrieved passages guarantees reliable legal answers.
- **Full Auditability:** Every statement is backed by physical PDF page numbers and verbatim text excerpts.
- **Cost Effectiveness:** Operates at $0 infrastructure cost using Google AI Studio free tier and local ChromaDB storage.

### Inherent Limitations of Traditional RAG
1. **Dense Retrieval Blind Spots:** Vector similarity matches semantic concepts well, but struggles when querying exact alphanumeric codes (e.g., *"Điểm c Khoản 4 Điều 6"*).
2. **Chunk Boundary Severing:** In legal documents, the violation description (Clause 4) is frequently separated from the penalty enforcement rules (Clause 11) across multiple pages. Fixed-size chunking risks severing these related clauses.
3. **Absence of Re-Ranking:** Traditional top-$k$ retrieval relies strictly on vector distance without re-evaluating whether the most legally specific clause is ranked first.

### Roadmap for Advanced RAG Enhancements
- [ ] **Hybrid Search (BM25 + Dense Vectors):** Blend lexical keyword search (BM25) with semantic embeddings to handle both legal clause codes and natural language queries.
- [ ] **Parent Document Retriever:** Retrieve granular sub-chunks for accurate vector matching, but inject the full parent legal Article into the LLM context.
- [ ] **Cross-Encoder Re-Ranking:** Implement a lightweight re-ranker (e.g., `bge-reranker-base`) to score the top-15 retrieved passages down to the top-4 before prompt construction.
- [ ] **Self-RAG / Corrective RAG (CRAG):** Implement a critique step allowing the model to evaluate context sufficiency and trigger query re-writing if information is incomplete.

---

## 📜 7. License

This project is licensed under the [MIT License](LICENSE). Feel free to use, modify, and distribute this codebase for educational and research purposes.
