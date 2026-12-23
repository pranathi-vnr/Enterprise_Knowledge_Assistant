"""
Streamlit UI for the Enterprise Knowledge Intelligence Assistant.

Features:
- Upload company documents (PDF/DOCX/TXT/MD) into the local data/ folder.
- Build/rebuild the vector index.
- Ask natural-language questions and see a grounded answer with source citations.
"""

from pathlib import Path

import streamlit as st

from rag import CHROMA_DIR, ask, index_documents

# ---------- Page setup ----------
st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 Enterprise Knowledge Intelligence Assistant")
st.caption("Ask questions in natural language. Answers are grounded in your internal documents (RAG).")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# ---------- Sidebar: document management ----------
with st.sidebar:
    st.header("Document library")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Supported: PDF, Word (.docx), Text, Markdown.",
    )

    if uploaded_files:
        saved = 0
        for uploaded in uploaded_files:
            dest = DATA_DIR / uploaded.name
            dest.write_bytes(uploaded.getbuffer())
            saved += 1
        st.success(f"Saved {saved} file(s) to the data folder.")

    st.divider()
    st.subheader("Indexed documents")
    existing = sorted(p.name for p in DATA_DIR.iterdir() if p.is_file())
    if existing:
        for name in existing:
            st.write(f"- {name}")
    else:
        st.info("No documents yet. Upload some files to get started.")

    st.divider()
    top_k = st.slider("Sources to retrieve (top-k)", min_value=2, max_value=8, value=4)

    if st.button("Build / Rebuild Index", type="primary", use_container_width=True):
        with st.spinner("Reading documents, chunking, and embedding..."):
            try:
                result = index_documents(DATA_DIR, persist_dir=CHROMA_DIR)
                st.success(result["message"])
                st.caption(f"Documents: {result['documents']} | Chunks: {result['chunks']}")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    st.caption(
        "Tip: rebuild the index after adding or removing documents so answers reflect the latest files."
    )


# ---------- Main area: Q&A ----------
st.subheader("Ask a question")

# Keep chat history in the session so the conversation feels natural.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used"):
                for src in msg["sources"]:
                    st.write(f"- {src}")

# Chat input.
question = st.chat_input("e.g., What is the company's leave policy?")

if question:
    # Show the user's question.
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate and show the answer.
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            try:
                result = ask(question, top_k=top_k, persist_dir=CHROMA_DIR)
                answer = result["answer"]
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    with st.expander("Sources used"):
                        for src in sources:
                            st.write(f"- {src}")
                # Show the exact retrieved chunks for transparency/debugging.
                matches = result.get("matches", [])
                if matches:
                    with st.expander("Retrieved context (debug)"):
                        for i, m in enumerate(matches, start=1):
                            src = m["metadata"].get("source", "unknown")
                            dist = m.get("distance")
                            st.markdown(f"**{i}. {src}** (distance: {dist:.4f})" if dist is not None else f"**{i}. {src}**")
                            st.write(m["text"])
            except Exception as e:
                answer = f"Error: {e}"
                sources = []
                st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
