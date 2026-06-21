<div align="center">

```
██╗███╗   ██╗███████╗██╗ ██████╗ ██╗  ██╗████████╗    ███████╗███╗   ██╗ ██████╗ ██╗███╗   ██╗███████╗
██║████╗  ██║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝    ██╔════╝████╗  ██║██╔════╝ ██║████╗  ██║██╔════╝
██║██╔██╗ ██║███████╗██║██║  ███╗███████║   ██║       █████╗  ██╔██╗ ██║██║  ███╗██║██╔██╗ ██║█████╗  
██║██║╚██╗██║╚════██║██║██║   ██║██╔══██║   ██║       ██╔══╝  ██║╚██╗██║██║   ██║██║██║╚██╗██║██╔══╝  
██║██║ ╚████║███████║██║╚██████╔╝██║  ██║   ██║       ███████╗██║ ╚████║╚██████╔╝██║██║ ╚████║███████╗
╚═╝╚═╝  ╚═══╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝       ╚══════╝╚═╝  ╚═══╝ ╚═════╝ ╚═╝╚═╝  ╚═══╝╚══════╝
```

### *Talk to your documents. Get answers grounded in what they actually say.*

A Retrieval-Augmented Generation (RAG) chatbot that turns static PDFs into a queryable knowledge base.

---

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Gemini](https://img.shields.io/badge/Google_Gemini-2.5_Flash-8E75B2?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

</div>

---

## 📌 Why This Exists

Large Language Models are confident — sometimes *too* confident. Ask a base LLM a question about a 40-page contract, a research paper, or a policy document, and it will either say "I don't have access to that" or, worse, hallucinate an answer that sounds plausible but isn't grounded in the actual text.

**Insight Engine** solves this with Retrieval-Augmented Generation: instead of relying on what the model memorized during training, it retrieves the *actual relevant passages* from your uploaded PDFs and feeds them to the model as context before generating an answer. The result is a chatbot that answers from your documents — not from guesswork.

This isn't a toy demo. It's a working pipeline that handles the full lifecycle: ingesting PDFs, chunking and embedding text, storing vectors, retrieving relevant context, and generating grounded answers — with a real UI on top.

---

## 🗂️ Table of Contents

- [Why This Exists](#-why-this-exists)
- [How It Works](#-how-it-works)
- [Tech Stack & Reasoning](#-tech-stack--reasoning)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [The Migration Story: OpenAI → Gemini](#-the-migration-story-openai--gemini)
- [Known Limitations](#-known-limitations)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)

---

## ⚙️ How It Works

RAG sounds abstract until you see the pipeline laid out. Here's exactly what happens between a PDF upload and a chatbot answer:

```
 ┌──────────────┐
 │  PDF Upload   │   User uploads a PDF via the Streamlit sidebar
 │              │
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │   Text        │   PDFs are parsed and split into overlapping chunks
 │  Extraction & │   (preserves context across chunk boundaries)
 │   Chunking    │
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  Embedding    │   Each chunk is converted into a high-dimensional
 │  Generation   │   vector that captures its semantic meaning
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  FAISS Vector │   Vectors are indexed for fast similarity search —
 │     Store     │   this becomes the document's "searchable memory"
 └──────┬───────┘
        │
        │   User asks a question
        ▼
 ┌──────────────┐
 │   Similarity  │   The question is embedded and matched against
 │    Search     │   the most semantically relevant chunks
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  Context +    │   Retrieved chunks are passed directly into the prompt
 │   Prompt      │   via a "stuff" chain alongside the user's question
 │  Construction │
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  Gemini 2.5   │   The LLM generates an answer grounded in the
 │     Flash     │   retrieved context — not from memory alone
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │   Streamlit   │   Answer is displayed to the user in a chat
 │      UI       │   interface, with the conversation maintained
 └──────────────┘
```

The key design principle here is **separation of concerns**: ingestion, retrieval, and generation are distinct stages. This isn't just clean engineering — it means each stage can be independently improved (swap the embedding model, upgrade the retrieval strategy, change the LLM) without rewriting the whole system.

---

## 🛠️ Tech Stack & Reasoning

| Layer | Technology | Why |
|---|---|---|
| **UI / Frontend** | Streamlit | Fastest path from Python logic to an interactive web UI — no separate frontend build needed, which matters when iterating quickly on a RAG pipeline |
| **PDF Parsing** | PyPDF2 | Extracts raw text from each page of the uploaded PDF before it's split into chunks |
| **Orchestration** | LangChain | Handles the plumbing between document loaders, text splitters, embeddings, and the LLM, so the pipeline logic stays readable instead of being a pile of glue code |
| **Chaining Strategy** | LangChain `create_stuff_documents_chain` | Passes all retrieved chunks directly into the prompt in one shot (a "stuff" chain) — simple and effective for smaller documents, though it doesn't scale to very large context sets the way map-reduce or refine chains do |
| **Vector Store** | FAISS | A fast, in-memory similarity search library from Meta AI — well suited for single-session or small-to-medium document collections without needing a hosted vector database |
| **LLM** | Google Gemini 2.5 Flash | Chosen for its strong cost-to-performance ratio and generous free-tier limits, making it practical for iterative development without hitting usage walls |
| **Language** | Python | The natural choice given LangChain, FAISS, and the broader RAG/ML ecosystem are Python-first |

---

## ✨ Features

- **📄 PDF Upload & Parsing** — Upload a PDF via the sidebar and start querying its contents immediately
- **🔍 Semantic Search, Not Keyword Search** — Finds conceptually relevant passages even when the exact wording differs from the user's question
- **💬 Conversational Interface** — A familiar chat UI built on Streamlit, maintaining context across a session
- **⚡ Fast Inference** — Powered by Gemini 2.5 Flash, optimized for low-latency responses
- **🔌 Swappable LLM Backend** — Originally built on OpenAI, migrated to Gemini — the architecture is designed to not be locked to a single provider

---

## 📁 Project Structure

```
insight-engine/
│
├── app.py              # Everything — UI, PDF parsing, chunking, embedding, retrieval, and chat logic
├── requirements.txt     # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A Google Gemini API key ([Get one here](https://ai.google.dev/))

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/insight-engine.git
cd insight-engine

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the root directory:

```bash
GOOGLE_API_KEY=your_gemini_api_key_here
```

### Run It

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`), upload one or more PDFs, and start asking questions.

---

## 🔄 The Migration Story: OpenAI → Gemini

This project originally ran on OpenAI's API. The switch to Google Gemini 2.5 Flash wasn't just a swap of API keys — it meant:

- Re-mapping LangChain's embedding and chat model interfaces to Gemini's SDK
- Resolving a cascade of dependency conflicts across different LangChain versions, since LangChain's ecosystem moves fast and breaking changes between minor versions are common
- Validating that retrieval quality held up with a different embedding model — embeddings from different providers aren't interchangeable, since they live in different vector spaces

This process highlighted something most RAG tutorials skip: **the LLM is replaceable, but the embedding model is load-bearing.** If you change embedding models, you have to re-embed and rebuild your vector index — you can't mix and match.

---

## ⚠️ Known Limitations

Being upfront about what this currently *doesn't* do, because that's more useful than overselling it:

- **No retrieval evaluation** — there's currently no systematic way to measure whether the retrieved chunks are actually the most relevant ones (e.g., no precision/recall metrics on retrieval quality)
- **Single retrieval strategy** — relies purely on dense vector similarity search; no keyword-based (sparse) retrieval layered on top
- **No cost/latency tracking** — token usage and response time aren't currently logged or analyzed
- **In-memory vector store** — FAISS here runs in-memory, so the index doesn't persist between sessions unless explicitly saved/loaded

---

## 🛣️ Roadmap

The honest next step for this project is closing the gap between "a working RAG demo" and "a RAG system with measurable, defensible quality." Planned directions:

- **[ ] Multi-PDF Support** — Currently supports one document at a time; extending to multiple PDFs with source-aware retrieval, so answers can be traced back to a specific document
- **[ ] Retrieval Evaluation** — Build a small evaluation set of question-answer pairs and measure retrieval precision/recall, so retrieval quality is provable rather than assumed
- **[ ] Hybrid Search** — Combine dense vector search (FAISS) with sparse keyword search (e.g., BM25), since pure semantic search can miss exact-match queries like names, codes, or numbers
- **[ ] Cost & Latency Analysis** — Instrument the pipeline to track token usage and response time per query, to understand the real-world cost of scaling this up
- **[ ] Persistent Vector Store** — Move from in-memory FAISS to a persisted index (disk-based FAISS or a hosted vector DB) so documents don't need re-embedding every session
- **[ ] Chunking Strategy Experiments** — Test different chunk sizes and overlap strategies and measure their effect on answer quality, rather than using default splitter settings
- **[ ] Source Citation in Answers** — Surface which document/page a given answer was pulled from, so users can verify the source themselves

---

## 🤝 Contributing

This is an active learning project, and contributions or suggestions — especially around evaluation methodology or retrieval improvements — are genuinely welcome.

```bash
git checkout -b feature/your-feature-name
git commit -m "feat: describe what you added"
git push origin feature/your-feature-name
```

Open a Pull Request, or open an issue first if you want to discuss an approach before building it.

---

<div align="center">

**Built to answer questions from documents, grounded in what they actually say — not what a model assumes.**

`insight-engine` · Python · Streamlit · LangChain · FAISS · Google Gemini 2.5 Flash

</div>
