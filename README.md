# AgenticX – Document Q&A with Citations

AgenticX-Document-QA is a Retrieval-Augmented Generation (RAG) application for asking grounded questions about uploaded PDF documents. Answers should cite the source document and page number, and the application should explicitly say when the requested information is unavailable.

## Project status

**Day 3: PDF processing and text chunking**

The project scaffold, PDF-processing module, text cleaning, and text chunking module are implemented. Embeddings, vector storage, retrieval, answer generation, and the Streamlit interface will be added in subsequent development days.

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

## PDF processing (Day 2)

The `src/pdf_processor.py` module validates `.pdf` files and extracts text page by page with PyPDF. Each returned page dictionary contains:

- `text`: cleaned text from that page
- `page_number`: a 1-based page number
- `source`: document filename
- `source_path`: path used for processing
- `document_metadata`: normalized PDF metadata

Invalid file types and missing/non-PDF files raise `InvalidPDFError`. Unreadable or damaged PDFs raise `CorruptedPDFError`. PDFs with no pages or no extractable text raise `EmptyPDFError`.

Run the Day 2 tests with:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install "pypdf>=5,<7" "pytest>=8,<9"
python -m pytest tests/test_pdf_processor.py -q
```

## Text preprocessing and chunking (Day 3)

`src/text_splitter.py` cleans extracted PDF text and splits each page into configurable chunks. Cleaning normalizes line endings and repeated whitespace while preserving words, punctuation, paragraphs, and meaningful page content.

`split_pages_into_chunks(pages, chunk_size=1000, overlap=150)` returns chunk dictionaries containing:

- `text`: cleaned, chunked text
- `source`: document filename
- `source_path`: document path
- `page_number`: original 1-based PDF page number
- `document_metadata`: a copied PDF metadata dictionary
- `chunk_index`: chunk position within the page

Metadata dictionaries are copied so chunk consumers cannot mutate the source page or one another. Chunk overlap must be smaller than chunk size.

Two chunking strategies are available:

- `fixed` (default): the existing fixed-size sliding-window strategy.
- `recursive`: paragraph-first recursive character splitting, then sentence boundaries,
  line breaks/spaces, and characters as a final fallback.

Select a strategy with `strategy="fixed"` or `strategy="recursive"`:

```python
from src.text_splitter import split_pages_into_chunks

chunks = split_pages_into_chunks(
    pages,
    chunk_size=1000,
    overlap=150,
    strategy="recursive",
)
```

`RAGPipeline` exposes the same choice through `chunk_strategy`, defaulting to `"fixed"`:

```python
pipeline = RAGPipeline(chunk_strategy="recursive")
```

Thresholds and chunking parameters should be selected for the document/evaluation use case;
this project does not assume a universal optimal chunk size or overlap.

Run all tests with:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

## Text embeddings

A text embedding converts text into a numerical vector that captures semantic meaning. The embedding module uses the open-source `sentence-transformers/all-MiniLM-L6-v2` model, which produces 384-dimensional vectors suitable for local semantic search.

`src/embeddings.py` provides:

- `load_embedding_model()`, with one cached model instance per model name
- `embed_text()` for a single text
- `embed_texts()` for batch processing
- `embed_chunks()` to copy document chunks and attach an `embedding` field

Example:

```python
from src.embeddings import embed_chunks, embed_text

query_vector = embed_text("What does the document say?")
chunk_vectors = embed_chunks(chunks)
```

The first model use downloads model data from Hugging Face unless it is already cached. Chunk dictionaries remain unchanged because `embed_chunks()` returns copies with embeddings attached. Embeddings will later be stored in ChromaDB and compared with question embeddings during semantic retrieval.

Run embedding tests without downloading a model:

```powershell
python -m pytest tests/test_embeddings.py -q
```

## Persistent vector storage

ChromaDB is an open-source vector database that stores document embeddings for semantic
search. In RAG applications, the vector database makes previously embedded document chunks
available for efficient similarity lookup.

`src/vector_store.py` provides `PersistentVectorStore`, which:

- creates or loads a named collection in a local persistent directory;
- embeds document chunks with the existing Sentence Transformers module;
- stores chunk text, embeddings, and citation/source metadata;
- generates stable chunk IDs and supports duplicate checking or upsert;
- retrieves and deletes records by ID or deletes a source document.

Nested metadata is flattened or serialized into Chroma-compatible scalar values. Source,
page number, chunk index, and document metadata remain available for later citations.
Persistent data can be reopened by constructing the store with the same directory and
collection name.

## LLM answer generation

`src/llm_handler.py` generates answers from retrieved document chunks using a configurable
Ollama, OpenAI, or Anthropic provider. Provider calls use Python's standard-library HTTP
client; no hosted-provider SDK is required. `python-dotenv` loads local `.env` configuration.

Supported environment variables include:

- `LLM_PROVIDER`: `ollama` (default), `openai`, or `anthropic`
- `LLM_MODEL`: provider model name; Ollama defaults to `llama3.2`
- `OPENAI_API_KEY`: required for OpenAI
- `ANTHROPIC_API_KEY`: required for Anthropic
- `OLLAMA_BASE_URL`: local Ollama URL
- `OLLAMA_NUM_PREDICT`: maximum Ollama response tokens (default `1024`)
- `LLM_TIMEOUT_SECONDS`: optional provider request timeout (default `300`)

Copy `.env.example` to `.env` and set values locally. `.env` is Git-ignored. Never commit real
keys. Ollama can run locally without an API key; OpenAI and Anthropic require provider
credentials and usage may incur provider charges.

The handler validates the question and retrieved context, adds source/page labels, and sends
a system prompt that permits answers only from supplied context. Missing information should
produce: "The answer is not available in the documents." The returned structure contains the
answer, provider/model details, question, and source metadata.

Example:

```python
from src.llm_handler import LLMHandler

handler = LLMHandler()
result = handler.generate_answer(question, retrieved_chunks)
```

### Ollama setup and local model verification

Install Ollama for Windows from the official Ollama installer, then open PowerShell and
start the local service:

```powershell
ollama serve
```

In a second PowerShell window, verify the installed models:

```powershell
ollama list
ollama pull llama3.2
ollama run llama3.2
```

If `ollama list` already shows `llama3.2`, no pull is needed. The application selects
`llama3.2` automatically when `LLM_PROVIDER=ollama` and `LLM_MODEL` is unset.

Copy `.env.example` to `.env` and use:

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
LLM_TIMEOUT_SECONDS=300
OLLAMA_NUM_PREDICT=1024
```

Run the Streamlit application from the project directory:

```powershell
cd "D:\AgenticX – Document Q&A"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

If a request times out, confirm Ollama is running and the model is listed, then retry with
a larger `LLM_TIMEOUT_SECONDS` if the machine is slow. Do not set the timeout lower than
the time required for local generation. Ollama connection failures should be fixed by
starting `ollama serve`; missing-model failures should be fixed with
`ollama pull llama3.2`. Check Ollama itself with `ollama run llama3.2` before debugging
the application.

## Semantic retrieval

Semantic search compares the meaning of a user question with the meaning of stored document
chunks. `src/retriever.py` converts the question to a vector with the same
`all-MiniLM-L6-v2` embedding model used for document chunks, then sends that vector to
ChromaDB. ChromaDB returns the nearest chunk vectors according to the collection's configured
distance metric.

`top_k` controls the maximum number of chunks returned. Retrieval results preserve:

- chunk text;
- chunk ID;
- source document;
- page number;
- chunk index;
- flattened stored metadata;
- ChromaDB distance and its metric.

Distances are not relabeled as similarities. ChromaDB collections created by this project
use L2 distance by default, for which lower values are closer; a cosine similarity of
`1 - distance` is exposed only when the collection metric is explicitly cosine.

Example:

```python
from src.retriever import SemanticRetriever

retriever = SemanticRetriever(vector_store, top_k=4)
results = retriever.retrieve("What does the document say about retrieval?")
```

### RAG relevance policy

`RAGPipeline` has an opt-in, explicit maximum-distance relevance policy. It is disabled by
default; no universal threshold is assumed. Configure it from application code (or an
application-specific environment/configuration layer) with values appropriate to the
collection and embedding model:

```python
pipeline = RAGPipeline(
    relevance_distance_threshold=0.3,
    relevance_metric="cosine",  # or "l2" or "ip"
)
```

For ChromaDB's `cosine`, `l2`, and `ip` metrics, the configured threshold is compared as
`distance <= threshold` (lower distance means more similar). ChromaDB's inner-product
(`ip`) distance is understood here as `1 - inner_product`; its 1-distance value is exposed
for clarity without labeling it as cosine similarity. `relevance_metric` must match the
retriever's `distance_metric`, and thresholds should be selected and validated for the
chosen metric and embeddings; they are not transferable benchmarks. Missing or unsupported
distances are not silently accepted.

`PersistentVectorStore` can create a collection for a selected metric:

```python
store = PersistentVectorStore(
    "chroma_db",
    distance_metric="cosine",  # "l2", "cosine", or "ip"
)
```

Existing collections keep their ChromaDB configuration. A requested metric can only be
applied when creating or opening/configuring the collection consistently; mismatched
existing collection settings should be resolved rather than silently rewritten.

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
| `OLLAMA_NUM_PREDICT` | Maximum Ollama response tokens |
| `LLM_TIMEOUT_SECONDS` | Provider request timeout in seconds |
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
