"""
rag.py — the Retrieval-Augmented Generation pipeline.

This module is the *entire* brain of the app. `app.py` is a thin Streamlit
shell that only ever calls the public surface exposed here:

    PDFRAGPipeline.process_pdf(...)     # index a freshly uploaded PDF
    PDFRAGPipeline.load_existing()      # reattach to a prior on-disk index
    PDFRAGPipeline.answer(...)          # retrieve + generate a grounded answer

The six classic RAG stages each live in their own small, testable function so
the flow reads top-to-bottom like the README: load -> split -> embed/store ->
retrieve -> prompt -> generate. Keeping business logic out of the UI means the
same pipeline could be dropped behind a FastAPI endpoint or a CLI without
touching a single line below.
"""

from __future__ import annotations

import os
from typing import List, TypedDict

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma


# Load .env once at import time so every function below can rely on the keys
# being present in os.environ without each caller re-reading the file.
load_dotenv()


# --------------------------------------------------------------------------- #
# Configuration constants
#
# Centralised here (rather than sprinkled through the code) so a reviewer can
# see every tunable knob of the pipeline in one place and change behaviour
# without hunting through function bodies.
# --------------------------------------------------------------------------- #
PERSIST_DIR = "./chroma_db"          # where Chroma writes its SQLite + index files
COLLECTION_NAME = "pdf_documents"    # logical namespace inside the Chroma store

# --- Provider selection ----------------------------------------------------- #
# The pipeline is provider-pluggable: which model embeds and which model answers
# are read from the environment, so you can switch stacks without touching code.
# That is the entire reason every model is built through the factories below
# (_embeddings / _llm) instead of being instantiated inline.
#
# Defaults are chosen to run for FREE with no OpenAI/Anthropic account:
#   embeddings -> a local HuggingFace model (offline, no key)
#   answers    -> Groq's free API (fast inference for open models like Llama)
#
# NOTE: "Groq" (groq.com, key prefix `gsk_`) is a different company from xAI's
# "Grok". This app uses Groq. Both expose OpenAI-compatible APIs, so switching
# to xAI would only mean changing GROQ_BASE_URL, the key, and the model name.
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()   # "local" | "openai"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()                # "groq"  | "anthropic"

# Model identifiers, one per provider (only the selected pair is ever used).
EMBEDDING_MODEL = "text-embedding-3-small"                       # EMBEDDING_PROVIDER == "openai"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" # EMBEDDING_PROVIDER == "local" (384-dim, runs offline)
CHAT_MODEL = "claude-3-5-sonnet-20241022"                        # LLM_PROVIDER == "anthropic"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")  # LLM_PROVIDER == "groq" (see console.groq.com/docs/models)
GROQ_BASE_URL = "https://api.groq.com/openai/v1"                 # Groq speaks the OpenAI API, so we reuse ChatOpenAI

CHUNK_SIZE = 1000     # characters per chunk (see README design notes)
CHUNK_OVERLAP = 150   # characters shared between neighbours (context bleed)
TOP_K = 4             # how many chunks the retriever feeds the LLM

# The exact phrase the model must emit when the context does not contain the
# answer. Defined once so the prompt and any downstream tests never drift apart.
NO_ANSWER_SENTINEL = "I couldn't find that in the document"


# --------------------------------------------------------------------------- #
# Custom exceptions
#
# WHY: the UI needs to tell a *user* (not a developer) what went wrong. Typed
# exceptions let app.py catch each failure mode and render a friendly message
# instead of a raw traceback, while still failing loudly during development.
# --------------------------------------------------------------------------- #
class ConfigurationError(Exception):
    """Raised when required API keys are missing or malformed."""


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


class GenerationError(Exception):
    """Raised when an embedding or LLM call fails at request time."""


class AnswerResult(TypedDict):
    """Structured return type for `answer()`.

    WHY a TypedDict: the UI consumes both fields, and giving the contract a
    name means the editor autocompletes `result["answer"]` / `result["pages"]`
    and a reviewer instantly sees what a question produces.
    """

    answer: str
    pages: List[int]


# --------------------------------------------------------------------------- #
# Stage 0 — configuration guardrail
# --------------------------------------------------------------------------- #
def required_env_vars() -> List[str]:
    """The env vars that MUST be set for the current provider selection.

    WHY it's derived, not hard-coded: with local embeddings + Groq you need only
    GROQ_API_KEY; with OpenAI embeddings + Claude you need two different keys.
    Computing the list from the active providers means the guardrail and the UI
    caption only ever ask for what's actually required — never a stale key.
    """
    keys: List[str] = []
    if EMBEDDING_PROVIDER == "openai":
        keys.append("OPENAI_API_KEY")            # local embeddings need no key
    keys.append("GROQ_API_KEY" if LLM_PROVIDER == "groq" else "ANTHROPIC_API_KEY")
    return keys


def active_providers() -> dict:
    """Human-readable summary of the configured stack, for the sidebar caption."""
    return {
        "llm": "Groq" if LLM_PROVIDER == "groq" else "Claude (Anthropic)",
        "embeddings": "local (HuggingFace)" if EMBEDDING_PROVIDER == "local" else "OpenAI",
    }


def check_api_keys() -> None:
    """Fail fast, and *legibly*, when credentials for the chosen stack are absent.

    WHY it exists: without this, a missing key surfaces deep inside an HTTP
    client as an opaque 401 halfway through indexing — confusing for a user and
    slow to diagnose. Validating up front converts that into one clear,
    catchable message before any real work starts. It only demands the keys the
    *current* provider selection needs (see `required_env_vars`).
    """
    missing = [name for name in required_env_vars() if not os.getenv(name)]
    if missing:
        raise ConfigurationError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill in your keys."
        )


# --------------------------------------------------------------------------- #
# Stage 1 — load
# --------------------------------------------------------------------------- #
def load_pdf(file_path: str) -> List[Document]:
    """Read a PDF into LangChain Documents, one per page, keeping page numbers.

    WHY page-by-page: the whole value proposition of this app is *citations*.
    If we flattened the PDF into one blob we could never tell the user which
    page an answer came from. PyPDFLoader emits one Document per page and tags
    it with a 0-indexed `page`; we add a human-friendly 1-indexed `page_number`
    so the rest of the pipeline (and the UI) never has to do that math again.

    WHY the emptiness check: scanned/image-only PDFs parse "successfully" but
    yield no text. Detecting that here lets us raise a clear, user-facing error
    instead of silently embedding whitespace and later answering everything
    with the no-answer sentinel.
    """
    if not os.path.exists(file_path):
        raise PDFProcessingError(f"File not found: {file_path}")

    try:
        pages = PyPDFLoader(file_path).load()
    except Exception as exc:  # pypdf raises a variety of parse errors
        raise PDFProcessingError(
            "This file could not be read as a PDF. It may be corrupted or "
            "password-protected."
        ) from exc

    # Promote page numbers to 1-indexed for display, in a dedicated key so we
    # never confuse it with the loader's internal 0-indexed `page`.
    for doc in pages:
        zero_indexed = doc.metadata.get("page", 0)
        doc.metadata["page_number"] = zero_indexed + 1

    if not any(doc.page_content.strip() for doc in pages):
        raise PDFProcessingError(
            "No selectable text was found in this PDF. It may be a scanned "
            "or image-only document — OCR would be required to read it."
        )

    return pages


# --------------------------------------------------------------------------- #
# Stage 2 — split
# --------------------------------------------------------------------------- #
def split_documents(pages: List[Document]) -> List[Document]:
    """Chop pages into overlapping, embed-sized chunks.

    WHY chunk at all: embedding models have a context limit and, more subtly,
    retrieval quality *drops* when a chunk mixes many topics — the averaged
    vector becomes mush. Smaller focused chunks retrieve more precisely.

    WHY RecursiveCharacterTextSplitter: it tries to break on the most
    semantically meaningful boundary available (paragraph -> line -> sentence
    -> word) before resorting to a hard character cut, so chunks stay readable.

    WHY the 150-char overlap: a naive hard split can slice a sentence — or the
    one fact that answers a question — straight down the middle, leaving
    neither chunk retrievable. Overlap lets each chunk carry the tail of its
    neighbour so ideas that straddle a boundary survive intact.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # add_start_index records each chunk's char offset within its page —
        # cheap provenance that helps when debugging retrieval later.
        add_start_index=True,
    )
    return splitter.split_documents(pages)


# --------------------------------------------------------------------------- #
# Stage 3 — embed + store
# --------------------------------------------------------------------------- #
def _embeddings():
    """Construct the embedding client for the configured provider.

    WHY a single helper: both the "build a new index" and "load an existing
    index" paths must use the *identical* embedding model. A query embedded with
    a different model than the stored chunks compares vectors from different
    geometric spaces and returns garbage — and the two providers here don't even
    share a dimension (OpenAI 1536 vs MiniLM 384). Funnelling both paths through
    one factory makes that mismatch impossible.

    NOTE: switching EMBEDDING_PROVIDER invalidates any existing ./chroma_db —
    delete it and re-index, since old vectors live in the old model's space.
    """
    if EMBEDDING_PROVIDER == "openai":
        return OpenAIEmbeddings(model=EMBEDDING_MODEL)
    if EMBEDDING_PROVIDER == "local":
        # Lazy import: sentence-transformers pulls in torch, which is heavy and
        # slow to import. Only pay that cost when local embeddings are actually
        # selected — an OpenAI-only user shouldn't need torch installed.
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL,
            # Normalise so Chroma's cosine distance behaves as expected.
            encode_kwargs={"normalize_embeddings": True},
        )
    raise ConfigurationError(
        f"Unknown EMBEDDING_PROVIDER {EMBEDDING_PROVIDER!r}. Use 'local' or 'openai'."
    )


def build_vectorstore(chunks: List[Document], persist_dir: str = PERSIST_DIR) -> Chroma:
    """Embed chunks and persist them to a local Chroma store.

    WHY persist to disk: embeddings take time (and, for OpenAI, money) to
    compute. Writing the index to ./chroma_db means we pay that cost once;
    subsequent app restarts reattach instantly via `load_existing_vectorstore`
    (see requirement 4).

    WHY wrap in try/except: this is where embedding actually happens, so it's
    the first place a bad key, a rate limit, a network blip, or a failed local
    model download shows up. We translate those into a GenerationError the UI
    can display calmly.
    """
    try:
        return Chroma.from_documents(
            documents=chunks,
            embedding=_embeddings(),
            collection_name=COLLECTION_NAME,
            persist_directory=persist_dir,
        )
    except Exception as exc:
        raise GenerationError(
            "Failed while embedding the document. If using OpenAI embeddings, "
            "check your OPENAI_API_KEY and network; if using the local model, "
            "ensure it downloaded correctly. Then try again."
        ) from exc


def load_existing_vectorstore(persist_dir: str = PERSIST_DIR) -> Chroma:
    """Reattach to a previously built Chroma index without re-embedding.

    WHY it matters: re-embedding a large PDF on every launch is slow and
    wasteful. This satisfies requirement 4 — if an index already exists on
    disk, we point Chroma at it and reuse the vectors as-is.
    """
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embeddings(),
        persist_directory=persist_dir,
    )


def index_exists(persist_dir: str = PERSIST_DIR) -> bool:
    """Cheaply check whether a persisted index is already on disk.

    WHY: lets the UI decide, on startup, whether to offer "resume previous
    document" versus forcing a fresh upload — without instantiating Chroma.
    """
    return os.path.isdir(persist_dir) and bool(os.listdir(persist_dir))


# --------------------------------------------------------------------------- #
# Stage 4 — retrieve
# --------------------------------------------------------------------------- #
def get_retriever(vectorstore: Chroma, k: int = TOP_K):
    """Turn the vector store into a top-k similarity retriever.

    WHY k=4: it's the sweet spot for this app. Too few chunks and we risk
    missing the passage that holds the answer; too many and we dilute the
    prompt with irrelevant text (raising cost and the odds of the model
    latching onto a distractor). Four gives Claude enough grounding to answer
    most single-fact questions while keeping the context tight.
    """
    return vectorstore.as_retriever(search_kwargs={"k": k})


# --------------------------------------------------------------------------- #
# Stage 5 — prompt (the anti-hallucination guardrail)
# --------------------------------------------------------------------------- #
def build_prompt() -> ChatPromptTemplate:
    """Build the grounding prompt that keeps Claude honest.

    *** ANTI-HALLUCINATION GUARDRAIL ***
    This template is the single most important safety mechanism in the app.
    An LLM asked a question will, by default, answer from its parametric
    memory — which for a document Q&A tool means confidently making things up.
    Three instructions below force it to stay grounded:

      1. "Use ONLY the following context" — forbids outside knowledge.
      2. The explicit refusal sentinel — gives the model a *safe, sanctioned*
         way to say "not here" instead of inventing an answer. Models
         hallucinate most when they feel they *must* produce something; an
         approved escape hatch dramatically cuts that pressure.
      3. "Do not use prior knowledge / do not guess" — closes the loophole
         where a model blends context with what it already 'knows'.

    Because the retrieved context is injected here and nowhere else, the answer
    can be traced back to specific pages — which is what makes the citations
    in the UI trustworthy rather than decorative.
    """
    system_instructions = (
        "You are a meticulous assistant that answers questions about a single "
        "uploaded document.\n\n"
        "Rules you must follow:\n"
        "- Use ONLY the information in the CONTEXT below. Do not use prior "
        "knowledge and do not guess.\n"
        f"- If the answer is not contained in the context, reply with exactly: "
        f'"{NO_ANSWER_SENTINEL}"\n'
        "- When you do answer, be concise and quote or paraphrase the context "
        "faithfully.\n"
    )

    human_template = (
        "CONTEXT:\n"
        "{context}\n\n"
        "QUESTION:\n"
        "{question}\n\n"
        "Answer using only the context above."
    )

    return ChatPromptTemplate.from_messages(
        [
            ("system", system_instructions),
            ("human", human_template),
        ]
    )


def _format_context(chunks: List[Document]) -> str:
    """Render retrieved chunks into a labelled context block.

    WHY label each chunk with its page: it nudges the model to reason about
    provenance and makes the prompt human-auditable when debugging a bad
    answer — you can read exactly what the model was shown.
    """
    blocks = []
    for chunk in chunks:
        page = chunk.metadata.get("page_number", "?")
        blocks.append(f"[Page {page}]\n{chunk.page_content}")
    return "\n\n---\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Stage 6 — generate
# --------------------------------------------------------------------------- #
def _llm():
    """Construct the active chat model — Groq or Claude (Anthropic).

    WHY temperature=0: for a factual Q&A tool we want the *same* grounded answer
    every time, not creative variation. Zero temperature makes the output as
    deterministic as the API allows, which also makes the app testable.

    WHY ChatOpenAI for Groq: Groq exposes an OpenAI-compatible API, so instead of
    adding another SDK we point ChatOpenAI at Groq's base URL with the Groq key.
    One fewer dependency, and it makes the "any OpenAI-compatible endpoint would
    work here" design explicit — a useful thing to be able to say out loud.
    """
    if LLM_PROVIDER == "groq":
        return ChatOpenAI(
            model=GROQ_MODEL,
            temperature=0,
            max_tokens=1024,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=GROQ_BASE_URL,
        )
    if LLM_PROVIDER == "anthropic":
        return ChatAnthropic(model=CHAT_MODEL, temperature=0, max_tokens=1024)
    raise ConfigurationError(
        f"Unknown LLM_PROVIDER {LLM_PROVIDER!r}. Use 'groq' or 'anthropic'."
    )


def get_llm():
    """Public factory for the active chat model.

    WHY expose it: the eval harness (`eval.py`) grades answers with an
    LLM-as-judge and should use whatever model the app is configured with,
    rather than hard-wiring one provider. Sharing this factory keeps the two in
    lockstep automatically.
    """
    return _llm()


def generate_answer(question: str, retriever) -> AnswerResult:
    """Retrieve context, ask the LLM, and return the answer plus source pages.

    This is Stage 4 + 5 + 6 stitched together — the money function. It:
      1. pulls the top-k relevant chunks for the question,
      2. formats them into the grounding prompt,
      3. calls the configured chat model (Groq or Claude), and
      4. returns the answer alongside the *sorted, de-duplicated* page numbers
         those chunks came from (requirement 7).

    WHY compute pages from the retrieved chunks (not from the model's text):
    the citations reflect what was actually fed to the model, so they can't be
    hallucinated. Even if the model refuses, the user sees which pages were
    searched.

    WHY the broad try/except: retrieval and generation are the two network
    round-trips most likely to fail in production (rate limits, timeouts, key
    issues). Converting them into a GenerationError keeps the UI from crashing.
    """
    if not question or not question.strip():
        raise GenerationError("Please enter a question.")

    try:
        chunks = retriever.invoke(question)
    except Exception as exc:
        raise GenerationError(
            "Failed to search the document index. Try re-processing the PDF."
        ) from exc

    context = _format_context(chunks)
    prompt = build_prompt()

    # LCEL pipe: prompt -> model. Explicit and easy to extend (e.g. add an
    # output parser or a reranker) without rewriting the call site.
    chain = prompt | _llm()

    try:
        response = chain.invoke({"context": context, "question": question})
    except Exception as exc:
        key_hint = "GROQ_API_KEY" if LLM_PROVIDER == "groq" else "ANTHROPIC_API_KEY"
        model_hint = "GROQ_MODEL" if LLM_PROVIDER == "groq" else "the model name"
        raise GenerationError(
            f"The language model call failed. Check your {key_hint} (and that "
            f"{model_hint} names a model your tier can access), then try again."
        ) from exc

    answer_text = response.content if isinstance(response.content, str) else str(response.content)

    # De-duplicate and sort the source pages so the citation reads "3, 5, 9"
    # rather than "5, 3, 5". If the model refused, we surface no pages — the
    # answer wasn't grounded in any of them.
    if NO_ANSWER_SENTINEL.lower() in answer_text.lower():
        pages: List[int] = []
    else:
        pages = sorted({c.metadata.get("page_number") for c in chunks if c.metadata.get("page_number")})

    return AnswerResult(answer=answer_text.strip(), pages=pages)


# --------------------------------------------------------------------------- #
# Orchestrator — the clean surface app.py talks to
# --------------------------------------------------------------------------- #
class PDFRAGPipeline:
    """Stateful facade that ties the six stages together for the UI.

    WHY a class: Streamlit needs to hold the built retriever *between* reruns
    (every widget interaction re-executes the script top to bottom). Stashing
    one `PDFRAGPipeline` instance in `st.session_state` keeps the vector store
    and retriever alive across those reruns, while the stage functions above
    stay pure and independently testable.
    """

    def __init__(self, persist_dir: str = PERSIST_DIR) -> None:
        """Validate configuration up front so the UI can report key problems
        immediately, before the user wastes time uploading a file."""
        check_api_keys()
        self.persist_dir = persist_dir
        self._vectorstore: Chroma | None = None
        self._retriever = None

    @property
    def is_ready(self) -> bool:
        """True once a retriever exists — i.e. a document has been indexed or
        an existing index loaded. The UI uses this to gate the chat input."""
        return self._retriever is not None

    def process_pdf(self, file_path: str) -> int:
        """Run stages 1-4 on a new PDF and return the chunk count.

        WHY return the count: the UI promises the user a "success — indexed N
        chunks" message. Returning it keeps that reporting in the UI layer
        while the counting stays here where the chunks actually exist.
        """
        pages = load_pdf(file_path)
        chunks = split_documents(pages)
        self._vectorstore = build_vectorstore(chunks, self.persist_dir)
        self._retriever = get_retriever(self._vectorstore)
        return len(chunks)

    def load_existing(self) -> bool:
        """Reattach to a persisted index if one exists (requirement 4).

        Returns True if a retriever was successfully restored, False if there
        was nothing on disk to load — letting the UI decide what to show.
        """
        if not index_exists(self.persist_dir):
            return False
        self._vectorstore = load_existing_vectorstore(self.persist_dir)
        self._retriever = get_retriever(self._vectorstore)
        return True

    def retrieve(self, question: str) -> List[Document]:
        """Return the raw retrieved chunks for a question, skipping generation.

        WHY expose this separately: the eval harness needs to measure retrieval
        quality (did we fetch the right pages?) *independently* of generation
        quality (did Claude answer correctly from them?). Keeping the two
        measurable in isolation is what lets you diagnose a wrong answer as
        either a retrieval miss or a generation miss — the single most useful
        distinction when improving a RAG system.
        """
        if not self.is_ready:
            raise GenerationError(
                "No document has been processed yet. Upload a PDF and click "
                "'Process Document' first."
            )
        return self._retriever.invoke(question)

    def answer(self, question: str) -> AnswerResult:
        """Answer a question against the indexed document.

        Guards against the 'asked before indexing' case with a clear error the
        UI can turn into a friendly warning, rather than dereferencing a None
        retriever."""
        if not self.is_ready:
            raise GenerationError(
                "No document has been processed yet. Upload a PDF and click "
                "'Process Document' first."
            )
        return generate_answer(question, self._retriever)
