"""
Core RAG (Retrieval-Augmented Generation) logic for the Enterprise Knowledge Assistant.

Pipeline:
1. Load documents (PDF, DOCX, TXT/MD) from a folder.
2. Split them into overlapping text chunks.
3. Embed chunks with a sentence-transformer model and store them in ChromaDB.
4. For a user question: embed the question, retrieve the most relevant chunks.
5. Send the question + retrieved context to an LLM to generate a grounded answer.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

import chromadb
from chromadb.utils import embedding_functions
from docx import Document
from docx.table import Table
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

# Load variables from a .env file if present (API keys, model names, etc.)
load_dotenv()
try:
    secrets = st.secrets
except Exception:
    secrets = {}

# ---- Configuration (overridable via environment variables) ----
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = "enterprise_docs"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Chunking controls: size is in characters (simple and dependency-light).
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ---------- 1) Document loading ----------

def load_pdf(path: Path) -> str:
    """Extract text from a PDF, page by page."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def load_docx(path: Path) -> str:
    """Extract text from a Word .docx document, including tables."""
    parts = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        else:
            parts.append(block.text)
    return "\n".join(parts)


def load_text_file(path: Path) -> str:
    """Read plain text / markdown files."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(data_dir: str | Path) -> list[dict]:
    """
    Walk a folder and load supported documents.

    Returns a list of dicts: {"text": ..., "source": ..., "doc_type": ...}
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_text_file,
        ".md": load_text_file,
    }

    documents: list[dict] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        loader = loaders.get(path.suffix.lower())
        if loader is None:
            # Skip unsupported file types silently.
            continue
        try:
            text = loader(path).strip()
        except Exception as e:
            # A corrupt or protected file should not stop the whole index.
            print(f"Skipping {path.name}: {e}")
            continue
        if not text:
            continue
        documents.append(
            {
                "text": text,
                "source": str(path.relative_to(data_dir)),
                "doc_type": path.suffix.lower().lstrip("."),
            }
        )
    return documents


# ---------- 2) Chunking ----------

def clean_text(text: str) -> str:
    """Normalize whitespace so chunks are cleaner."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Split text into overlapping chunks.

    Overlap keeps context across boundaries so an answer that spans two chunks
    is still retrievable.
    """
    text = clean_text(text)
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(documents: list[dict]) -> tuple[list[str], list[dict], list[str]]:
    """
    Convert documents into parallel lists Chroma can ingest:
    - ids: unique id per chunk
    - documents: chunk texts
    - metadatas: source info per chunk (used for citations)
    """
    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict] = []

    for doc_index, doc in enumerate(documents):
        chunks = chunk_text(doc["text"])
        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"doc{doc_index}_chunk{chunk_index}"
            ids.append(chunk_id)
            texts.append(chunk)
            metadatas.append(
                {
                    "source": doc["source"],
                    "doc_type": doc["doc_type"],
                    "chunk_index": chunk_index,
                }
            )
    return texts, metadatas, ids


# ---------- 3) Vector store (ChromaDB + embeddings) ----------

def get_embedding_function():
    """
    Create a local embedding function.

    sentence-transformers downloads the model once and runs it locally, so
    document embeddings do not require an external API call.
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def get_collection(persist_dir: str | Path = CHROMA_DIR):
    """Open (or create) a persistent Chroma collection."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},  # cosine similarity works well for text
    )


def index_documents(data_dir: str | Path, persist_dir: str | Path = CHROMA_DIR) -> dict:
    """
    Build/rebuild the vector index from documents in data_dir.

    Returns a small summary useful for the UI.
    """
    documents = load_documents(data_dir)
    texts, metadatas, ids = build_chunks(documents)

    # Recreate the collection so the index exactly matches the current data folder.
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # Collection may not exist yet.

    collection = get_collection(persist_dir)

    # Chroma limits how many records can be added in one call.
    batch_size = client.get_max_batch_size()
    for i in range(0, len(texts), batch_size):
        collection.add(
            documents=texts[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
            ids=ids[i:i + batch_size],
        )

    return {
        "documents": len(documents),
        "chunks": len(texts),
        "message": f"Indexed {len(documents)} document(s) into {len(texts)} chunk(s).",
    }


# ---------- 4) Retrieval ----------

def retrieve(query: str, top_k: int = 4, persist_dir: str | Path = CHROMA_DIR) -> list[dict]:
    """
    Return the top_k most relevant chunks for a query.

    Each result contains the chunk text, its source metadata, and a distance
    score (lower distance = more similar for cosine distance).
    """
    collection = get_collection(persist_dir)
    if collection.count() == 0:
        return []

    result = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches: list[dict] = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    for text, meta, dist in zip(docs, metas, dists):
        matches.append({"text": text, "metadata": meta, "distance": dist})
    return matches


def format_context(matches: list[dict]) -> str:
    """Format retrieved chunks into a context block for the LLM prompt."""
    parts = []
    for i, match in enumerate(matches, start=1):
        source = match["metadata"].get("source", "unknown")
        parts.append(f"[Source {i}: {source}]\n{match['text']}")
    return "\n\n".join(parts)


# ---------- 5) Answer generation (LLM) ----------

SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant.
Answer the user's question using ONLY the provided context from company documents.

Rules:
- If the answer is not in the context, say: "I could not find this in the available documents."
- Be clear and concise.
- Cite sources by mentioning the source name (e.g., "Source: HR_Policy.pdf").
- Do not make up information that is not supported by the context.
"""


def generate_answer(query: str, matches: list[dict]) -> str:
    """
    Send the question and retrieved context to the LLM and return its answer.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    context = format_context(matches)
    user_prompt = f"""Context from company documents:
{context}

Question: {query}

Answer based only on the context above."""

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,  # low temperature for factual, consistent answers
    )
    return response.choices[0].message.content.strip()


def ask(question: str, top_k: int = 4, persist_dir: str | Path = CHROMA_DIR) -> dict:
    """
    End-to-end RAG query: retrieve relevant chunks, then generate an answer.

    Returns both the answer and the retrieved sources so the UI can show citations.
    """
    matches = retrieve(question, top_k=top_k, persist_dir=persist_dir)
    if not matches:
        return {
            "answer": "No indexed documents were found. Please add documents and build the index first.",
            "sources": [],
        }

    answer = generate_answer(question, matches)

    # Deduplicate sources for a clean citation list.
    seen = set()
    sources = []
    for m in matches:
        src = m["metadata"].get("source", "unknown")
        if src not in seen:
            seen.add(src)
            sources.append(src)

    return {"answer": answer, "sources": sources, "matches": matches}