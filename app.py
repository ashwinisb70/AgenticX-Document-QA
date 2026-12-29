import hashlib
import html
import logging
import math
import os

import streamlit as st

from src.rag_pipeline import RAGPipeline, RAGPipelineError


logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="AgenticX | Document Q&A",
    page_icon="A",
    layout="wide",
)


CSS = """
<style>
:root {
  --bg: #0b1020;
  --bg-elevated: #11182a;
  --panel: #151e35;
  --panel-soft: #11182a;
  --border: rgba(148, 163, 184, 0.16);
  --border-bright: rgba(139, 92, 246, 0.38);
  --text: #f8fafc;
  --muted: #9aa8c3;
  --purple: #8b5cf6;
  --blue: #60a5fa;
}

.stApp {
  background:
    radial-gradient(circle at 82% 8%, rgba(91, 71, 181, 0.14), transparent 28rem),
    linear-gradient(145deg, #090d19 0%, #0d1425 58%, #0b1020 100%);
  color: var(--text);
}

[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stToolbar"] {
  right: 1rem;
}

section[data-testid="stSidebar"] {
  background: rgba(12, 18, 34, 0.96);
  border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] > div {
  padding-top: 1.35rem;
}

#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 1180px;
  padding-top: 1rem;
  padding-bottom: 3rem;
}

.brand-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.25rem;
  min-height: 68px;
  padding: 0.65rem 0 1.15rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid var(--border);
}

.brand-lockup {
  display: flex;
  align-items: center;
  gap: 0.8rem;
}

.brand-mark {
  display: grid;
  place-items: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, #7c3aed, #2563eb);
  color: white;
  font-size: 1rem;
  font-weight: 800;
  box-shadow: 0 8px 24px rgba(79, 70, 229, 0.28);
}

.brand-name {
  color: var(--text);
  font-size: 1.08rem;
  font-weight: 760;
  line-height: 1.15;
}

.brand-subtitle {
  color: var(--muted);
  font-size: 0.76rem;
  margin-top: 0.18rem;
}

.top-nav {
  display: flex;
  align-items: center;
  gap: 1.15rem;
  white-space: nowrap;
}

.top-nav a {
  color: var(--muted);
  text-decoration: none;
  font-size: 0.84rem;
  font-weight: 650;
}

.top-nav a:hover { color: #c4b5fd; }

.workspace-kicker {
  color: #a78bfa;
  font-size: 0.72rem;
  font-weight: 800;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  margin-bottom: 0.55rem;
}

.workspace-title {
  color: var(--text);
  font-size: clamp(2rem, 4vw, 3.15rem);
  line-height: 1.05;
  font-weight: 760;
  letter-spacing: -0.035em;
  margin: 0 0 0.65rem;
}

.workspace-description {
  color: var(--muted);
  max-width: 650px;
  line-height: 1.65;
  margin-bottom: 1.35rem;
}

.sidebar-title {
  color: var(--text);
  font-size: 0.98rem;
  font-weight: 750;
  margin: 0.15rem 0 0.85rem;
}

.upload-panel,
.document-card,
.project-card,
.question-card,
.answer-card,
.citation-card {
  background: rgba(21, 30, 53, 0.88);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: 0 16px 38px rgba(3, 7, 18, 0.18);
}

.upload-panel {
  padding: 0.85rem;
  margin-bottom: 0.9rem;
}

[data-testid="stFileUploader"] {
  padding: 0.25rem;
}

[data-testid="stFileUploaderDropzone"] {
  background: #0f1729;
  border: 1px dashed rgba(139, 92, 246, 0.48);
  border-radius: 12px;
}

[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
  color: var(--muted) !important;
}

.document-card {
  padding: 0.9rem;
  margin: 0.65rem 0 0.85rem;
}

.document-row {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  min-width: 0;
}

.document-icon {
  display: grid;
  place-items: center;
  flex: 0 0 auto;
  width: 36px;
  height: 43px;
  border-radius: 8px;
  background: rgba(96, 165, 250, 0.12);
  color: #93c5fd;
  font-size: 0.68rem;
  font-weight: 800;
  border: 1px solid rgba(96, 165, 250, 0.22);
}

.document-name {
  color: var(--text);
  font-size: 0.82rem;
  font-weight: 700;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.document-meta {
  color: var(--muted);
  font-size: 0.72rem;
  margin-top: 0.15rem;
}

.project-card {
  padding: 0.9rem 1rem;
  margin-top: 1.1rem;
}

.project-card-title {
  color: var(--text);
  font-size: 0.78rem;
  font-weight: 750;
  margin-bottom: 0.35rem;
}

.project-card p {
  color: var(--muted);
  font-size: 0.74rem;
  line-height: 1.5;
  margin: 0;
}

.question-card {
  padding: 1.05rem;
  margin-bottom: 1rem;
}

div[data-testid="stTextArea"] textarea {
  background: #0d1528 !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  min-height: 112px;
}

div[data-testid="stTextArea"] textarea:focus {
  border-color: var(--border-bright) !important;
  box-shadow: 0 0 0 1px var(--border-bright) !important;
}

div[data-testid="stTextArea"] label,
div[data-testid="stFileUploader"] label {
  color: var(--text) !important;
  font-size: 0.84rem;
  font-weight: 700;
}

.stButton > button {
  border-radius: 10px !important;
  border: 1px solid var(--border) !important;
  background: rgba(17, 24, 42, 0.92) !important;
  color: var(--text) !important;
  font-weight: 700 !important;
  min-height: 40px;
  transition: 160ms ease;
}

.stButton > button:hover {
  border-color: rgba(139, 92, 246, 0.55) !important;
  color: #ddd6fe !important;
  background: rgba(30, 38, 66, 0.95) !important;
}

.ask-button button {
  background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
  border: none !important;
  box-shadow: 0 10px 24px rgba(79, 70, 229, 0.24);
}

.suggestion-label {
  color: var(--muted);
  font-size: 0.74rem;
  margin: 0.35rem 0 0.55rem;
}

.section-heading {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
  margin: 1.7rem 0 0.75rem;
}

.section-heading h2 {
  color: var(--text);
  font-size: 1.1rem;
  margin: 0;
}

.section-heading span {
  color: var(--muted);
  font-size: 0.72rem;
}

.answer-card {
  min-height: 190px;
  padding: 1.15rem;
}

.st-key-answer-box,
[data-testid="stElementContainer"]:has(.st-key-answer-box) {
  min-height: 190px;
  background: rgba(21, 30, 53, 0.88);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: 0 16px 38px rgba(3, 7, 18, 0.18);
  padding: 1.15rem;
}

.answer-empty,
.citations-empty {
  display: grid;
  place-items: center;
  min-height: 155px;
  text-align: center;
  color: var(--muted);
  border: 1px dashed rgba(148, 163, 184, 0.18);
  border-radius: 12px;
  background: rgba(10, 16, 31, 0.38);
  padding: 1.25rem;
}

.answer-empty strong,
.citations-empty strong {
  color: #dbeafe;
  display: block;
  margin-bottom: 0.35rem;
  font-size: 0.86rem;
}

.answer-empty p,
.citations-empty p {
  margin: 0;
  max-width: 560px;
  font-size: 0.79rem;
  line-height: 1.55;
}

.citation-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.8rem;
}

.citation-card {
  padding: 1rem;
  min-height: 155px;
}

.citation-top {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  color: var(--muted);
  font-size: 0.72rem;
  margin-bottom: 0.75rem;
}

.citation-doc {
  color: #dbeafe;
  font-weight: 700;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.citation-card p {
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.55;
  margin: 0;
}

[data-testid="stAlert"] {
  border-radius: 12px;
  border: 1px solid var(--border);
  background: rgba(21, 30, 53, 0.88);
}

@media (max-width: 760px) {
  .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
  .brand-header { align-items: flex-start; }
  .top-nav { display: none; }
  .workspace-title { font-size: 2.15rem; }
  .citation-grid { grid-template-columns: 1fr; }
}
</style>
"""


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def init_state() -> None:
    defaults = {
        "document": None,
        "documents": [],
        "ingested_signatures": set(),
        "ingestion_status": {},
        "pipeline": None,
        "pipeline_error": None,
        "answer": None,
        "citations": [],
        "answer_error": None,
        "uploader_version": 0,
        "question": "",
        "submitted_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_document() -> None:
    documents = st.session_state.documents
    pipeline = st.session_state.pipeline
    if pipeline is not None:
        for document in documents:
            try:
                pipeline.vector_store.delete_document(document["name"])
            except Exception as exc:
                st.session_state.ingestion_status = {
                    "error": f"Could not remove {document['name']}: {exc}"
                }
    st.session_state.documents = []
    st.session_state.document = None
    st.session_state.ingested_signatures = set()
    st.session_state.answer = None
    st.session_state.citations = []
    st.session_state.answer_error = None
    st.session_state.submitted_question = None
    st.session_state.uploader_version += 1
    st.rerun()


def clear_one_document(document_name: str) -> None:
    pipeline = st.session_state.pipeline
    if pipeline is not None:
        try:
            pipeline.vector_store.delete_document(document_name)
        except Exception as exc:
            st.session_state.ingestion_status = {
                "error": f"Could not remove {document_name}: {exc}"
            }
    st.session_state.documents = [
        document
        for document in st.session_state.documents
        if document["name"] != document_name
    ]
    st.session_state.ingested_signatures = {
        signature
        for signature in st.session_state.ingested_signatures
        if not signature.startswith(f"{document_name}\0")
    }
    st.session_state.answer = None
    st.session_state.citations = []
    st.session_state.answer_error = None
    st.session_state.submitted_question = None
    st.session_state.uploader_version += 1
    st.rerun()


def set_suggested_question(suggestion: str) -> None:
    st.session_state.question = suggestion
    st.session_state.question_input = suggestion


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    threshold = os.getenv("RAG_RELEVANCE_DISTANCE_THRESHOLD")
    metric = os.getenv("RAG_RELEVANCE_METRIC")
    threshold_value = None
    if threshold:
        try:
            threshold_value = float(threshold)
            if not math.isfinite(threshold_value):
                raise ValueError
        except ValueError as exc:
            raise RAGPipelineError(
                "RAG_RELEVANCE_DISTANCE_THRESHOLD must be a finite number."
            ) from exc
    return RAGPipeline(
        persist_directory=os.getenv("RAG_PERSIST_DIRECTORY", "chroma_db"),
        relevance_distance_threshold=threshold_value,
        relevance_metric=metric,
    )


def document_signature(document: object) -> str:
    data = document.getvalue()
    return f"{document.name}\0{document.size}\0{hashlib.sha256(data).hexdigest()}"


def render_header() -> None:
    st.markdown(
        """
        <div class="brand-header">
          <div class="brand-lockup">
            <div class="brand-mark">AX</div>
            <div>
              <div class="brand-name">AgenticX</div>
              <div class="brand-subtitle">Document Q&amp;A with Citations</div>
            </div>
          </div>
          <nav class="top-nav" aria-label="Primary navigation">
            <a href="#workspace">Workspace</a>
            <a href="#answer">Answer</a>
            <a href="#sources-citations">Sources</a>
          </nav>
        </div>
        """,
        unsafe_allow_html=True,
    )


init_state()
st.markdown(CSS, unsafe_allow_html=True)
render_header()

if st.session_state.pipeline is None:
    try:
        st.session_state.pipeline = get_pipeline()
    except Exception as exc:
        st.session_state.pipeline_error = str(exc)


with st.sidebar:
    st.markdown('<div class="sidebar-title">Document Library</div>', unsafe_allow_html=True)
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_version}",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_files:
        new_documents = []
        for uploaded in uploaded_files:
            if not uploaded.name.lower().endswith(".pdf"):
                st.session_state.ingestion_status = {
                    "error": f"{uploaded.name}: only PDF documents are supported."
                }
                continue
            if uploaded.size > 25 * 1024 * 1024:
                st.session_state.ingestion_status = {
                    "error": f"{uploaded.name}: the PDF must be smaller than 25 MB."
                }
                continue
            signature = document_signature(uploaded)
            if signature not in st.session_state.ingested_signatures:
                new_documents.append(uploaded)

        for uploaded in uploaded_files:
            if uploaded.name.lower().endswith(".pdf") and uploaded.size <= 25 * 1024 * 1024:
                existing = next(
                    (item for item in st.session_state.documents if item["name"] == uploaded.name),
                    None,
                )
                if existing is None:
                    st.session_state.documents.append({
                        "name": uploaded.name,
                        "size": uploaded.size,
                        "file": uploaded,
                    })

        if new_documents:
            if st.session_state.pipeline is None:
                st.error(
                    st.session_state.pipeline_error
                    or "The RAG pipeline could not be initialized."
                )
            else:
                with st.spinner("Ingesting PDFs into the document store..."):
                    try:
                        result = st.session_state.pipeline.ingest_pdfs(new_documents)
                        successful = set(result["documents_ingested"])
                        for uploaded in new_documents:
                            if uploaded.name in successful:
                                st.session_state.ingested_signatures.add(
                                    document_signature(uploaded)
                                )
                        st.session_state.ingestion_status = {
                            "success": (
                                f"Ingested {len(successful)} document(s) and "
                                f"{result['chunks']} chunk(s)."
                            ),
                            "errors": result["errors"],
                        }
                    except Exception as exc:
                        st.session_state.ingestion_status = {
                            "error": f"Document ingestion failed: {exc}"
                        }

    documents = st.session_state.documents
    if documents:
        for document in documents:
            safe_document_name = html.escape(document["name"])
            st.markdown(
                f"""
                <div class="document-card">
                  <div class="document-row">
                    <div class="document-icon">PDF</div>
                    <div style="min-width:0">
                      <div class="document-name" title="{safe_document_name}">{safe_document_name}</div>
                      <div class="document-meta">{format_size(document['size'])} · Ingested</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                f"Clear {document['name']}",
                key=f"clear_{document['name']}",
                on_click=clear_one_document,
                args=(document["name"],),
                use_container_width=True,
            )
        st.button("Clear all documents", on_click=clear_document, use_container_width=True)
    else:
        st.caption("No document selected.")

    if st.session_state.ingestion_status:
        status = st.session_state.ingestion_status
        if status.get("success"):
            st.success(status["success"])
        if status.get("error"):
            st.error(status["error"])
        for error in status.get("errors", []):
            st.error(f"{error['source']}: {error['error']}")

st.markdown('<div id="workspace"></div>', unsafe_allow_html=True)
st.markdown('<div class="workspace-kicker">AI document workspace</div>', unsafe_allow_html=True)
st.markdown('<h1 class="workspace-title">Chat with your documents.</h1>', unsafe_allow_html=True)

submitted_question = st.chat_input(
    "Ask a question about the document...",
    key="question_input",
    disabled=not st.session_state.documents,
)
st.markdown('<div class="suggestion-label">Suggested questions</div>', unsafe_allow_html=True)

suggestions = [
    "What are the main topics?",
    "Summarize the key findings",
    "What conclusions does it draw?",
]
cols = st.columns(3)
for index, (col, suggestion) in enumerate(zip(cols, suggestions)):
    with col:
        st.button(
            suggestion,
            key=f"suggestion_{index}",
            use_container_width=True,
            on_click=set_suggested_question,
            args=(suggestion,),
        )

status_col = st.columns([1])[0]
with status_col:
    if not st.session_state.documents:
        st.caption("Upload PDFs to enable the question workflow.")
    else:
        st.caption(f"Ready with {len(st.session_state.documents)} document(s)")

if submitted_question:
    question = submitted_question.strip()
    if not question:
        st.warning("Please enter a question.")
    elif not st.session_state.documents:
        st.session_state.submitted_question = None
        st.warning("Please upload a PDF document first.")
    else:
        st.session_state.submitted_question = question
        st.session_state.answer_error = None
        if st.session_state.pipeline is None:
            st.session_state.answer_error = (
                st.session_state.pipeline_error
                or "The RAG pipeline could not be initialized."
            )
        else:
            with st.spinner("Retrieving documents and generating an answer..."):
                try:
                    result = st.session_state.pipeline.ask_question(question)
                    st.session_state.answer = result["answer"]
                    st.session_state.citations = result["citations"]
                except Exception as exc:
                    logger.exception(
                        "Document answer generation failed for question %r",
                        question,
                    )
                    st.session_state.answer = None
                    st.session_state.citations = []
                    st.session_state.answer_error = f"Answer generation failed: {exc}"


if st.session_state.submitted_question and (
    st.session_state.answer or st.session_state.answer_error
):
    st.markdown('<div id="answer"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading"><h2>Answer</h2><span>AI response</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True, key="answer-box"):
        if st.session_state.answer_error:
            st.error(st.session_state.answer_error)
        elif st.session_state.answer:
            st.markdown(st.session_state.answer)


st.markdown('<div id="sources-citations"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading"><h2>Sources and citations</h2><span>Supporting passages</span></div>',
    unsafe_allow_html=True,
)

citations = st.session_state.citations
if citations:
    for citation in citations:
        source = citation.get("source") or "Unknown source"
        page_number = citation.get("page_number")
        page_label = f"Page {page_number}" if page_number is not None else "Page unavailable"
        with st.expander(f"{source} · {page_label}", expanded=False):
            st.caption(page_label)
            st.write(citation.get("text") or "")
else:
    st.markdown(
        """
        <div class="citations-empty">
          <div>
            <strong>No citations available yet</strong>
            <p>Source passages will appear here after a grounded answer is generated.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
