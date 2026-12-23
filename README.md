# Enterprise Knowledge Intelligence Assistant (RAG)

An AI-powered assistant that allows employees to ask questions in natural language and receive accurate answers based on internal company documents (PDF, DOCX, TXT, MD).

## Live Demo

**Try the deployed application:**  
https://enterpriseknowledgeassistant-vx3hroyikopebxb96o94sg.streamlit.app/

## How It Works (RAG Pipeline)

1. **Load:** Load documents from the `data/` folder (PDF, Word, text, and Markdown).
2. **Chunk:** Split documents into smaller overlapping pieces to preserve context.
3. **Embed:** Convert each chunk into a numerical vector using a local Sentence Transformers model.
4. **Store:** Store the vectors in a persistent ChromaDB collection.
5. **Retrieve:** Find the top-k most relevant document chunks for the user's question.
6. **Generate:** Use an LLM to generate answers based on the retrieved content, with source citations.

This process is called **Retrieval-Augmented Generation (RAG)**. It helps the model answer questions using the provided documents rather than relying only on its pre-trained knowledge.

## Project Structure

```text
enterprise-knowledge-assistant/
├── app.py               # Streamlit chat interface
├── rag.py               # RAG pipeline implementation
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── data/                # Company documents
│   └── sample_hr_policy.md
└── chroma_db/           # Persistent vector database
```

## Setup (Windows / PowerShell)

Clone the repository:

```powershell
git clone https://github.com/pranathi-vnr/Enterprise_Knowledge_Assistant.git
cd Enterprise_Knowledge_Assistant
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### Configure Environment Variables

Copy the example environment file:

```powershell
copy .env.example .env
```

Edit `.env` and provide your Groq API key and model configuration.

## Run the Application

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal.

## How to Use

1. Upload documents using the sidebar or place them in the `data/` folder.
2. Build or rebuild the document index.
3. Enter your question in the chat interface.
4. Receive answers based on the retrieved document content with source references.

## Key Libraries

- **Streamlit:** Web-based user interface.
- **ChromaDB:** Persistent vector database.
- **Sentence Transformers:** Generates document embeddings using `all-MiniLM-L6-v2`.
- **PyPDF / python-docx:** Extracts text from PDF and Word documents.
- **OpenAI:** LLM client supporting OpenAI-compatible APIs.
- **Groq:** Provides the LLM inference API.
- **Python-dotenv:** Loads environment variables from `.env`.

## Future Improvements

- **Better Chunking:** Implement token-aware chunking for more consistent context sizes.
- **Authentication & Access Control:** Add SSO and document-level permissions.
- **Hybrid Search:** Combine vector search with keyword-based retrieval (BM25).
- **Evaluation:** Measure answer quality using a predefined set of questions and answers.
- **More Document Formats:** Support PPTX, HTML, Confluence, and SharePoint integrations.
