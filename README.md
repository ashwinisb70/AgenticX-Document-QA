# AgenticX – Document Q&A with Citations

AgenticX-Document-QA is a Retrieval-Augmented Generation (RAG) application for asking grounded questions about uploaded PDF documents. Answers should cite the source document and page number, and the application should explicitly say when the requested information is unavailable.

## Project status

**Day 1: project setup**

This repository currently contains the initial project scaffold and configuration. PDF processing, embeddings, vector storage, retrieval, answer generation, and the Streamlit interface will be added in subsequent development days.

## Planned features

- PDF upload and page-by-page text extraction
- Configurable text chunking with overlap
- Local Sentence Transformers embeddings
- ChromaDB semantic storage and retrieval
- Configurable OpenAI, Anthropic, or Ollama LLM providers
- Answers grounded only in retrieved document context
- Document-name and page-number citations
- Clear handling of unavailable answers
- Streamlit upload, chat, history, and citation interface

## Technology stack

- Python
- LangChain
- PyPDF
- Sentence Transformers
- ChromaDB
- Streamlit
- OpenAI, Anthropic, or Ollama (configurable)
- pytest

## Repository layout

```text
AgenticX-Document-QA/
├── data/
│   └── sample.pdf
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm_handler.py
│   └── rag_pipeline.py
├── tests/
│   ├── __init__.py
│   ├── test_pdf_processor.py
│   └── test_rag_pipeline.py
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

## Day 1 setup

### 1. Create a virtual environment

Use Python 3.11 or 3.12 for the broadest ML/RAG package compatibility. The environment currently available on this machine is Python 3.14.4; confirm package compatibility before Day 2 installation.

From PowerShell:

```powershell
cd "D:\AgenticX – Document Q&A"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Configure environment variables

Copy [.env.example](.env.example) to `.env`, then add credentials only for the hosted provider you use. `.env` is ignored by Git and must never be committed.

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Configuration

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | Provider selection: `openai`, `anthropic`, or `ollama` |
| `LLM_MODEL` | Model name for the selected provider |
| `OPENAI_API_KEY` | OpenAI credential; required only for OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic credential; required only for Anthropic |
| `OLLAMA_BASE_URL` | Local Ollama server URL |
| `EMBEDDING_MODEL` | Sentence Transformers model name |
| `CHUNK_SIZE` | Target text chunk size |
| `CHUNK_OVERLAP` | Overlap between adjacent chunks |
| `TOP_K` | Number of chunks retrieved for an answer |

No API key belongs in source code or in this README.

## Testing

Tests will be added and run as modules are implemented:

```powershell
python -m pytest
```

## Screenshots

Screenshots will be added after the Streamlit interface is implemented.

## Future improvements

- Hybrid semantic and keyword retrieval
- Re-ranking
- Multi-PDF document management
- Session persistence
- Evaluation datasets and citation accuracy metrics
- Docker deployment

## Git workflow

Day 1 is not ready to push until the repository and files are verified. Example commands for the repository owner:

```powershell
cd "D:\AgenticX – Document Q&A"
git init
git add .
git commit -m "Day 1: initialize AgenticX Document QA project"
git branch -M main
git remote add origin https://github.com/ashwinisb70/AgenticX-Document-QA.git
git push -u origin main
```

Do not push automatically; execute this only after reviewing the files and creating the GitHub repository.
