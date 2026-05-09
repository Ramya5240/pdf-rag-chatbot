# 📚 PDF RAG Chatbot

Chat with any PDF using **Retrieval-Augmented Generation (RAG)**. Upload a document, ask questions in plain English, and get cited answers grounded in the actual text.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Anthropic](https://img.shields.io/badge/LLM-Claude-orange)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## How RAG Works

```
┌──────────────┐     ┌──────────────┐     ┌────────────────┐
│   PDF File   │────▶│  Text Chunks │────▶│   Embeddings   │
└──────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   ▼
                                          ┌────────────────┐
                                          │   ChromaDB     │
                                          │  Vector Store  │
                                          └───────┬────────┘
                                                  │
┌──────────────┐     ┌──────────────┐            │
│ User Question│────▶│   Embedding  │────────────▶│ Similarity Search
└──────────────┘     └──────────────┘            │
                                                  ▼
                                         ┌─────────────────┐
                                         │  Top-K Chunks   │
                                         └────────┬────────┘
                                                  │
                                                  ▼
                                         ┌─────────────────┐
                                         │ Claude Generates │
                                         │ Cited Answer    │
                                         └─────────────────┘
```

---

## Features

- 📄 **PDF ingestion** — extracts and chunks text with sliding window + overlap
- 🔢 **Local embeddings** — `all-MiniLM-L6-v2` via sentence-transformers (no API cost)
- 🗄 **ChromaDB** — local vector store, persists between sessions
- 💬 **Multi-turn chat** — maintains conversation history
- 📎 **Source citations** — every answer shows which pages it came from
- ⚡ **Two interfaces** — Streamlit web UI + CLI

---

## Quickstart

```bash
git clone https://github.com/yourusername/pdf-rag-chatbot.git
cd pdf-rag-chatbot

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add your Anthropic API key to .env
```

**Web UI:**
```bash
streamlit run app.py
```

**CLI — single question:**
```bash
python cli.py path/to/doc.pdf "What is the main argument?"
```

**CLI — interactive chat:**
```bash
python cli.py path/to/doc.pdf --interactive
```

---

## Project Structure

```
pdf-rag-chatbot/
├── rag/
│   ├── pdf_loader.py    # PDF extraction + sliding window chunking
│   ├── embeddings.py    # sentence-transformers wrapper (local)
│   ├── vector_store.py  # ChromaDB operations (store + query)
│   └── chain.py         # RAG chain: retrieve → prompt → generate
├── app.py               # Streamlit chat UI
├── cli.py               # Command-line interface
└── requirements.txt
```

---

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Embeddings | sentence-transformers (local) | No API cost, works offline |
| Vector DB | ChromaDB | Simple, local, no server needed |
| LLM | Claude Haiku | Fast, cheap, great at following instructions |
| Chunking | Sliding window + 150 char overlap | Prevents answers from falling on chunk boundaries |
| No framework | Raw SDK | Transparent, debuggable, no magic |

---

## Extending

**Swap to OpenAI embeddings:**
```python
# rag/embeddings.py
import openai
def embed_texts(texts):
    res = openai.embeddings.create(input=texts, model="text-embedding-3-small")
    return [r.embedding for r in res.data]
```

**Add more file types (DOCX, TXT):**
```python
# rag/pdf_loader.py — add a loader per file type
def load_docx(path): ...
def load_txt(path): ...
```

---

*Part of my AI Engineering portfolio. See also: [AI Research Agent](https://github.com/Ramya5240/ai-research-agent)*
