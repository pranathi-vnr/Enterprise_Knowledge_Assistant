# Enterprise Knowledge Intelligence Assistant (RAG)

An AI-powered assistant that lets employees ask questions in natural language and get answers grounded in internal company documents (PDF, DOCX, TXT, MD).

## How it works (RAG pipeline)

1. **Load** documents from the `data/` folder (PDF, Word, text/markdown).
2. **Chunk** each document into overlapping pieces (so context isn't lost at boundaries).
3. **Embed** each chunk into a vector using a local `sentence-transformers` model.
4. **Store** vectors in a persistent **ChromaDB** collection on disk.
5. **Retrieve** the top-k most similar chunks for a user's question.
6. **Generate** an answer with an LLM, using *only* the retrieved chunks as context, and cite sources.

This is "Retrieval-Augmented Generation": the model answers based on your documents, not just its training data.

## Project structure

```
enterprise-knowledge-assistant/
├── app.py               # Streamlit chat UI (upload, index, ask)
├── rag.py               # RAG logic: load -> chunk -> embed -> retrieve -> answer
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── data/                # Put your company documents here
│   └── sample_hr_policy.md
└── chroma_db/           # Persistent vector index (created after indexing)
```

## Setup (Windows / PowerShell)

```powershell
cd "enterprise-knowledge-assistant"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure the LLM:

```powershell
copy .env.example .env
# then edit .env and set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_MODEL)
```

> The LLM call uses the OpenAI-compatible API format, so you can point `OPENAI_BASE_URL` to any compatible provider (OpenAI, Azure OpenAI-compatible endpoints, local servers like Ollama/vLLM with an OpenAI-compatible API, etc.).

## Run

```powershell
streamlit run app.py
```

Then:
1. Upload documents in the sidebar (or drop files into `data/`).
2. Click **Build / Rebuild Index**.
3. Ask a question in the chat box.

## Key libraries

- **streamlit** – simple web UI.
- **chromadb** – local vector database (persistent).
- **sentence-transformers** – local text embeddings (`all-MiniLM-L6-v2` by default).
- **pypdf / python-docx** – extract text from PDF and Word files.
- **openai** – LLM client (OpenAI-compatible).
- **python-dotenv** – load `.env` config.

## Notes / next steps

- **Better chunking:** swap the character-based splitter for a token-aware splitter (e.g., `tiktoken`) for more consistent chunk sizes.
- **Auth & access control:** add SSO and per-document permissions before exposing real internal data.
- **Hybrid search:** combine vector search with keyword/BM25 for exact terms (policy numbers, IDs).
- **Evaluation:** keep a small set of Q&A pairs to measure answer quality as documents change.
- **More formats:** add loaders for PPTX, HTML, Confluence/SharePoint connectors.
