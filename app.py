"""
app.py — Streamlit UI for the PDF Q&A chatbot.

This file is deliberately *thin*: it owns presentation and session state only.
Every piece of RAG logic lives in rag.py. The rule of thumb — if a line touches
embeddings, retrieval, or the LLM, it belongs in rag.py, not here.
"""

import os
import tempfile

import streamlit as st

from rag import (
    PDFRAGPipeline,
    ConfigurationError,
    PDFProcessingError,
    GenerationError,
    active_providers,
    required_env_vars,
)

# --------------------------------------------------------------------------- #
# Page config — must be the first Streamlit call.
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PDF Q&A Chatbot",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Premium styling.
#
# Streamlit's stock widgets read as "a data tool". A portfolio piece should
# feel like a product, so we layer a cohesive design system on top: a soft
# gradient canvas, glassy panels, a single indigo->violet accent, generous
# spacing, and refined chat bubbles. Inspired by modern SaaS landing pages
# (leadgrids.com, kloak.app). Kept in one injected block so the styling story
# is easy to read and tweak in one place.
# --------------------------------------------------------------------------- #
def inject_styles() -> None:
    """Inject the custom CSS design system.

    WHY a function: keeps the (long) style string out of the main flow and
    documents intent, so the layout code below reads cleanly.
    """
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

          :root {
            --bg: #0b0b12;
            --panel: rgba(255, 255, 255, 0.035);
            --panel-border: rgba(255, 255, 255, 0.08);
            --text: #ececf3;
            --muted: #9a9ab0;
            --accent: #7c6cff;
            --accent-2: #b06cff;
            --accent-soft: rgba(124, 108, 255, 0.14);
            --radius: 18px;
          }

          /* Force Inter across the app. Streamlit renders text inside hashed
             `st-emotion-cache-*` wrappers that carry their own font-family, so
             a body-level rule loses on specificity — we have to target those
             wrappers and the markdown subtree directly. The :not() guards keep
             Material icon spans on their own icon font. */
          html, body, .stApp,
          [class*="st-emotion-cache"]:not([class*="icon" i]):not([data-testid*="icon" i]),
          .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown div,
          .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown li,
          .stButton button, [data-testid="stChatInput"] textarea,
          .hero-title, .hero-sub, .empty-card, .empty-card *,
          .sidebar-brand, .sidebar-hint, .source-pages {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
          }

          /* Ambient gradient canvas */
          .stApp {
            background:
              radial-gradient(1100px 600px at 12% -8%, rgba(124,108,255,0.16), transparent 55%),
              radial-gradient(900px 520px at 92% 8%, rgba(176,108,255,0.12), transparent 55%),
              var(--bg);
            color: var(--text);
          }

          /* Tighten the default top padding for a more product-like header */
          .block-container { padding-top: 3.2rem; max-width: 820px; }

          /* ---- Hero header ---- */
          .hero-title {
            font-size: 2.35rem; font-weight: 800; letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0; line-height: 1.1;
          }
          .hero-title .grad {
            background: linear-gradient(92deg, var(--accent), var(--accent-2));
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text;
          }
          .hero-sub {
            color: var(--muted); font-size: 1.02rem; font-weight: 400;
            margin: 0 0 0.4rem 0; max-width: 620px;
          }
          .hero-rule {
            height: 1px; border: 0; margin: 1.3rem 0 0.4rem 0;
            background: linear-gradient(90deg, var(--panel-border), transparent);
          }

          /* ---- Sidebar as a glass panel ---- */
          [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(19,19,29,0.92), rgba(11,11,18,0.92));
            border-right: 1px solid var(--panel-border);
            backdrop-filter: blur(12px);
          }
          [data-testid="stSidebar"] .sidebar-brand {
            font-weight: 700; font-size: 1.02rem; letter-spacing: -0.01em;
            display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.2rem;
          }
          [data-testid="stSidebar"] .sidebar-hint {
            color: var(--muted); font-size: 0.82rem; line-height: 1.5;
          }

          /* File uploader dropzone */
          [data-testid="stFileUploaderDropzone"] {
            background: var(--panel); border: 1px dashed var(--panel-border);
            border-radius: 14px;
          }

          /* ---- Buttons ---- */
          .stButton > button {
            width: 100%; border-radius: 12px; font-weight: 600;
            border: 1px solid var(--panel-border);
            transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease;
          }
          .stButton > button:hover {
            transform: translateY(-1px); border-color: var(--accent);
          }
          /* Primary (Process) button gets the gradient treatment */
          .stButton > button[kind="primary"] {
            background: linear-gradient(92deg, var(--accent), var(--accent-2));
            border: none; color: white;
            box-shadow: 0 8px 24px rgba(124,108,255,0.30);
          }
          .stButton > button[kind="primary"]:hover {
            box-shadow: 0 10px 30px rgba(124,108,255,0.42);
          }

          /* ---- Chat bubbles ---- */
          [data-testid="stChatMessage"] {
            background: var(--panel); border: 1px solid var(--panel-border);
            border-radius: var(--radius); padding: 0.35rem 0.35rem;
            backdrop-filter: blur(6px);
          }
          /* Source citation line under an answer */
          .source-pages {
            color: var(--muted); font-size: 0.8rem; font-style: italic;
            margin-top: 0.55rem; padding-top: 0.5rem;
            border-top: 1px solid var(--panel-border);
          }
          .source-pages b { color: var(--accent); font-style: normal; font-weight: 600; }

          /* Empty-state card in the main area */
          .empty-card {
            background: var(--panel); border: 1px solid var(--panel-border);
            border-radius: var(--radius); padding: 1.6rem 1.7rem; margin-top: 0.6rem;
          }
          .empty-card h4 { margin: 0 0 0.4rem 0; font-weight: 700; }
          .empty-card p { color: var(--muted); margin: 0; font-size: 0.94rem; line-height: 1.6; }

          /* Chat input polish */
          [data-testid="stChatInput"] {
            border-radius: 14px; border: 1px solid var(--panel-border);
            background: var(--panel);
          }

          /* Success/warning/error alerts: softer, rounded */
          [data-testid="stAlert"] { border-radius: 12px; }

          #MainMenu, footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Session state helpers.
#
# Streamlit re-runs this whole script on every interaction, so anything that
# must survive between runs (the pipeline, the chat log) lives in session_state.
# --------------------------------------------------------------------------- #
def init_state() -> None:
    """Initialise session state exactly once per session.

    WHY guard each key: on a rerun these already exist and must not be reset,
    or we'd wipe the conversation and the loaded index every keystroke.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []          # list[dict]: role, content, pages
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = None
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "pipeline_error" not in st.session_state:
        st.session_state.pipeline_error = None


def get_pipeline() -> PDFRAGPipeline | None:
    """Lazily construct the pipeline, caching it (or its config error).

    WHY here: building the pipeline validates API keys. Doing it lazily means
    the app still *renders* when keys are missing, so we can show a graceful
    message instead of a blank crash on import.
    """
    if st.session_state.pipeline is not None:
        return st.session_state.pipeline
    if st.session_state.pipeline_error is not None:
        return None
    try:
        pipeline = PDFRAGPipeline()
        # Reattach silently to any index left over from a previous session.
        pipeline.load_existing()
        st.session_state.pipeline = pipeline
        return pipeline
    except ConfigurationError as exc:
        st.session_state.pipeline_error = str(exc)
        return None


# --------------------------------------------------------------------------- #
# Sidebar — document ingestion controls.
# --------------------------------------------------------------------------- #
def render_sidebar(pipeline: PDFRAGPipeline | None) -> None:
    """Render the upload / process / clear controls and status captions."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">📄 Document</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sidebar-hint">Upload a PDF, then index it so the '
            "assistant can answer from its contents.</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
        process = st.button("Process Document", type="primary", disabled=pipeline is None)

        if process:
            _handle_process(uploaded, pipeline)

        # Persistent success banner so the chunk count survives reruns.
        if st.session_state.chunk_count is not None:
            st.success(f"Indexed {st.session_state.chunk_count} chunks — ready to chat.")

        st.write("")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

        # Bottom-of-sidebar help about required secrets. Built from the active
        # provider selection so it only ever names the keys actually needed.
        providers = active_providers()
        needed = " ".join(f"<code>{k}</code>" for k in required_env_vars())
        st.markdown("<hr class='hero-rule'>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="sidebar-hint">Answers via <b>{providers["llm"]}</b>, '
            f'embeddings via <b>{providers["embeddings"]}</b>.<br>'
            f"Set {needed} in a <code>.env</code> file.</div>",
            unsafe_allow_html=True,
        )


def _handle_process(uploaded, pipeline: PDFRAGPipeline | None) -> None:
    """Persist the upload to a temp file and run the indexing pipeline.

    WHY a temp file: PyPDFLoader reads from a path, but Streamlit hands us an
    in-memory buffer. We write it to a NamedTemporaryFile, index it, and delete
    it — the durable artefact is the Chroma index, not the raw PDF.
    """
    if uploaded is None:
        st.warning("Please choose a PDF file first.")
        return
    if pipeline is None:
        st.error("Pipeline unavailable — check your API keys (see below).")
        return

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        with st.spinner("Chunking and embedding your document…"):
            count = pipeline.process_pdf(tmp_path)

        st.session_state.chunk_count = count
        st.session_state.messages = []   # new document => fresh conversation
    except PDFProcessingError as exc:
        st.error(str(exc))
    except GenerationError as exc:
        st.error(str(exc))
    except Exception as exc:  # last-resort guard so the UI never tracebacks
        st.error(f"Unexpected error while processing the document: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# --------------------------------------------------------------------------- #
# Main area — header, history, and chat input.
# --------------------------------------------------------------------------- #
def render_header() -> None:
    """Render the product-style hero header."""
    st.markdown(
        '<div class="hero-title">📄 PDF Q&A <span class="grad">Chatbot</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="hero-sub">Ask questions and get answers grounded strictly '
        "in the document you upload — every response cites the pages it came "
        "from.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr class='hero-rule'>", unsafe_allow_html=True)


def render_history() -> None:
    """Replay the full conversation from session state on every rerun.

    WHY replay everything: Streamlit doesn't retain rendered widgets between
    runs, so the durable record *is* session_state.messages. We redraw it each
    time, appending sources under assistant turns.
    """
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("pages"):
                pages = ", ".join(str(p) for p in msg["pages"])
                st.markdown(
                    f'<div class="source-pages">Sources — <b>page(s) {pages}</b></div>',
                    unsafe_allow_html=True,
                )


def render_empty_state(pipeline: PDFRAGPipeline | None) -> None:
    """Show a friendly card when there's no document and no conversation yet."""
    ready = pipeline is not None and pipeline.is_ready
    if st.session_state.messages or ready:
        return
    st.markdown(
        '<div class="empty-card">'
        "<h4>Start by adding a document</h4>"
        "<p>Use the sidebar to upload a PDF and click "
        "<b>Process Document</b>. Once it's indexed, ask anything about it "
        "here and I'll answer using only what's inside — no outside guessing.</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def handle_chat(pipeline: PDFRAGPipeline | None) -> None:
    """Handle a new user question end to end.

    WHY the ready-check before calling the model: it satisfies the requirement
    to warn (not crash) when a user asks a question before indexing a PDF.
    """
    question = st.chat_input("Ask a question about your document…")
    if not question:
        return

    # Record + render the user's turn immediately for a responsive feel.
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if pipeline is None:
        _append_assistant(
            "The app isn't configured yet — please add your API keys "
            "(see the sidebar) and reload.",
            pages=[],
        )
        return
    if not pipeline.is_ready:
        with st.chat_message("assistant"):
            st.warning("Please upload and process a PDF before asking questions.")
        st.session_state.messages.append(
            {"role": "assistant",
             "content": "Please upload and process a PDF before asking questions.",
             "pages": []}
        )
        return

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = pipeline.answer(question)
                answer, pages = result["answer"], result["pages"]
            except GenerationError as exc:
                answer, pages = str(exc), []
            except Exception as exc:
                answer, pages = f"Unexpected error: {exc}", []

        st.markdown(answer)
        if pages:
            pages_str = ", ".join(str(p) for p in pages)
            st.markdown(
                f'<div class="source-pages">Sources — <b>page(s) {pages_str}</b></div>',
                unsafe_allow_html=True,
            )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "pages": pages}
    )


def _append_assistant(content: str, pages) -> None:
    """Render and persist an assistant message (used for config-error replies)."""
    with st.chat_message("assistant"):
        st.markdown(content)
    st.session_state.messages.append(
        {"role": "assistant", "content": content, "pages": pages}
    )


# --------------------------------------------------------------------------- #
# Entry point.
# --------------------------------------------------------------------------- #
def main() -> None:
    """Compose the page. Reads top-to-bottom like the UI itself."""
    inject_styles()
    init_state()

    pipeline = get_pipeline()

    # Graceful, non-traceback message when API keys are missing.
    if pipeline is None and st.session_state.pipeline_error:
        render_header()
        st.error(st.session_state.pipeline_error)
        st.info(
            "Add the keys to a `.env` file in the project root, then reload "
            "this page. See `.env.example` for the format."
        )
        render_sidebar(None)
        return

    render_sidebar(pipeline)
    render_header()
    render_history()
    render_empty_state(pipeline)
    handle_chat(pipeline)


if __name__ == "__main__":
    main()
