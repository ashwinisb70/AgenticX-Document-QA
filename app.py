import html

import streamlit as st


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
        "uploader_version": 0,
        "question": "",
        "submitted_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_document() -> None:
    st.session_state.document = None
    st.session_state.submitted_question = None
    st.session_state.uploader_version += 1
    st.rerun()


def set_suggested_question(suggestion: str) -> None:
    st.session_state.question = suggestion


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


with st.sidebar:
    st.markdown('<div class="sidebar-title">Document Library</div>', unsafe_allow_html=True)
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        accept_multiple_files=False,
        key=f"pdf_uploader_{st.session_state.uploader_version}",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is not None:
        if not uploaded.name.lower().endswith(".pdf"):
            st.error("Only PDF documents are supported.")
        elif uploaded.size > 25 * 1024 * 1024:
            st.error("The PDF must be smaller than 25 MB.")
        else:
            current = st.session_state.document
            if current is None or current["name"] != uploaded.name or current["size"] != uploaded.size:
                st.session_state.document = {
                    "name": uploaded.name,
                    "size": uploaded.size,
                    "file": uploaded,
                }

    document = st.session_state.document
    if document is not None:
        safe_document_name = html.escape(document["name"])
        st.markdown(
            f"""
            <div class="document-card">
              <div class="document-row">
                <div class="document-icon">PDF</div>
                <div style="min-width:0">
                  <div class="document-name" title="{safe_document_name}">{safe_document_name}</div>
                  <div class="document-meta">{format_size(document['size'])} · Uploaded</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Clear document", on_click=clear_document, use_container_width=True)
    else:
        st.caption("No document selected.")

    st.markdown(
        """
        <div class="project-card">
          <div class="project-card-title">About this workspace</div>
          <p>AgenticX helps teams explore document content and prepare cited answers. Backend processing will be connected separately.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown('<div id="workspace"></div>', unsafe_allow_html=True)
st.markdown('<div class="workspace-kicker">AI document workspace</div>', unsafe_allow_html=True)
st.markdown('<h1 class="workspace-title">Chat with your documents.</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="workspace-description">Ask focused questions about an uploaded PDF and prepare for cited, source-grounded responses. Document processing and AI answering are not connected yet.</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="question-card">', unsafe_allow_html=True)
question = st.text_area(
    "Your question",
    key="question",
    placeholder="Ask a question about the document...",
    height=112,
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

ask_col, status_col = st.columns([1, 3])
with ask_col:
    ask_clicked = st.button("Ask Question", use_container_width=True, type="primary")
with status_col:
    if document is None:
        st.caption("Upload a PDF to enable the question workflow.")
    else:
        st.caption(f"Ready with {document['name']}")

st.markdown("</div>", unsafe_allow_html=True)

if ask_clicked:
    if document is None:
        st.session_state.submitted_question = None
        st.warning("Please upload a PDF document first.")
    elif not question.strip():
        st.session_state.submitted_question = None
        st.warning("Please enter a question.")
    else:
        st.session_state.submitted_question = question.strip()


st.markdown('<div id="answer"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading"><h2>Answer</h2><span>AI response</span></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="answer-card">', unsafe_allow_html=True)
if st.session_state.submitted_question:
    st.markdown(
        """
        <div class="answer-empty">
          <div>
            <strong>Ready for AI answering</strong>
            <p>Your document and question are ready. AI-powered answering will be available after backend integration.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="answer-empty">
          <div>
            <strong>Your answer will appear here</strong>
            <p>Ask a question to reserve a response. AI-generated answers will be displayed here once backend integration is available.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
st.markdown("</div>", unsafe_allow_html=True)


st.markdown('<div id="sources-citations"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading"><h2>Sources and citations</h2><span>Supporting passages</span></div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="citations-empty">
      <div>
        <strong>No citations available yet</strong>
        <p>Source citations will appear here once the RAG pipeline is connected.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
