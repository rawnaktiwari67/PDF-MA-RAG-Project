# 📄 PDF Q&A Chatbot

A local, production-minded **Retrieval-Augmented Generation (RAG)** app that lets you upload a PDF and ask questions about it. Answers are grounded strictly in the document's text and cite the exact page numbers they came from, so the model can't quietly make things up.

---

## What it does

You upload a PDF; the app splits it into overlapping chunks, embeds them with a local model, and stores the vectors in a local ChromaDB index. When you ask a question, it retrieves the most relevant chunks and asks an LLM to answer **using only that retrieved context** — returning the answer plus the source pages.

The pipeline is **provider-pluggable**. By default it runs **entirely for free with no paid account**: embeddings come from a local HuggingFace model (offline, no key) and answers come from **Groq's** free API. Both the embedding and LLM providers are chosen with an environment variable, so you can switch to OpenAI embeddings or Anthropic Claude by editing `.env` — no code changes.

> **Note:** "Groq" (groq.com, key prefix `gsk_`) is a fast-inference company serving open models like Llama — it is **not** the same as xAI's "Grok". This app uses Groq.

---

## How the RAG pipeline works (six stages, plain English)

Everything below lives in [`rag.py`](rag.py), one small function per stage.

1. **Load** — The PDF is read one page at a time with `pypdf`, and each page keeps its page number in metadata. That page number is what powers the citations later, so it's captured at the very first step.
2. **Split** — Each page is chopped into ~1,000-character chunks with a 150-character overlap using `RecursiveCharacterTextSplitter`. Smaller, focused chunks retrieve far more precisely than whole pages, and the overlap keeps facts that straddle a boundary from being lost.
3. **Embed & store** — Every chunk is turned into a vector by the configured embedding model (by default the local `all-MiniLM-L6-v2`, 384 dimensions) and written to a persistent ChromaDB index in `./chroma_db`. Because it's persisted, we do this work only once.
4. **Retrieve** — Your question is embedded with the *same* model, and Chroma returns the top **k = 4** chunks whose vectors are closest to it. This is the "retrieval" in RAG.
5. **Prompt** — The retrieved chunks are injected into an explicit prompt template that orders the model to answer **only** from that context and to say *"I couldn't find that in the document"* when the answer isn't present. This is the anti-hallucination guardrail.
6. **Generate** — The LLM (Groq by default) reads the grounded prompt and produces the answer. The app returns it together with the de-duplicated, sorted list of source pages, which the UI shows beneath each reply.

---

## Setup

Requires **Python 3.10+**.

```bash
# 1. Clone and enter the project
cd pdf-rag-chatbot

# 2. Create and activate a virtual environment
python -m venv venv
# macOS / Linux:
source venv/bin/activate
# Windows (PowerShell):
venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env      # Windows: copy .env.example .env
#   then open .env and paste in your free Groq key (GROQ_API_KEY=gsk_...)
#   with the default settings, that is the ONLY key you need.

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a PDF in the sidebar, click **Process Document**, and start asking questions.

> On first run, the local embedding model (~90 MB) downloads once and is then cached, so indexing is instant afterwards.

### Or run with Docker

If you have Docker installed, steps 2–5 collapse into one command (you still need the `.env` file from step 4 — keys are injected at runtime, never baked into the image):

```bash
docker compose up --build
```

The Chroma index is mounted as a host volume (`./chroma_db`), so the embedded document survives container restarts.

### Configuration & keys

Two environment variables pick the stack; the rest depend on that choice:

| Variable | Values | Purpose |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | `local` (default) · `openai` | Which model embeds chunks |
| `LLM_PROVIDER` | `groq` (default) · `anthropic` | Which model answers |

| Key | Needed when | Get it here |
| --- | --- | --- |
| `GROQ_API_KEY` | `LLM_PROVIDER=groq` (**default**) | <https://console.groq.com/keys> — free |
| `OPENAI_API_KEY` | `EMBEDDING_PROVIDER=openai` | <https://platform.openai.com/api-keys> |
| `ANTHROPIC_API_KEY` | `LLM_PROVIDER=anthropic` | <https://console.anthropic.com/settings/keys> |

With the defaults (`local` + `groq`), **`GROQ_API_KEY` is the only key you need**. All values are read from `.env`, which is git-ignored — your secrets never get committed.

---

## Deployment

The app builds its vector store per session from the uploaded PDF, so it needs no persistent disk — just a host that can run a long-lived Streamlit process. Two free options below.

> **Why not Vercel?** Vercel is serverless (stateless functions, no persistent WebSocket server) and caps a function at 250 MB unzipped. Streamlit needs a long-running server, and this app's `torch` + `chromadb` stack is well over that limit. Use one of the hosts below instead.

### Streamlit Community Cloud (recommended, ~2 min)

1. Push this repo to GitHub (already done).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **New app** → pick this repo, branch `main`, main file `app.py`.
4. **Advanced settings → Python version: 3.12.** This is required — `requirements.txt` pins `numpy==1.26.4`, which has no wheels for Python 3.13.
5. Under **Secrets**, paste your key in TOML form (Streamlit exposes these as environment variables, which is exactly how the app reads config):
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   # optional overrides:
   # EMBEDDING_PROVIDER = "local"
   # LLM_PROVIDER = "groq"
   ```
6. **Deploy.** First boot is slow (it downloads `torch` + the local embedding model). If the 1 GB tier runs out of memory on the local embedder, switch to a hosted embedder by adding `EMBEDDING_PROVIDER = "openai"` and `OPENAI_API_KEY = "sk-..."` to Secrets — that drops the `torch` dependency entirely.

### Hugging Face Spaces (alternative, uses the existing Dockerfile)

1. Create a new **Space** → SDK **Docker** → link this repo (or push to it).
2. The included `Dockerfile` already exposes `8501` and binds `0.0.0.0`, so it runs as-is.
3. In **Settings → Variables and secrets**, add `GROQ_API_KEY`.

---

## Design decisions

**Why chunk overlap exists.** A hard split at exactly 1,000 characters will sometimes cut a sentence — or the single fact that answers a question — clean in half, leaving it in neither chunk's "center of gravity" and hard to retrieve. The 150-character overlap means each chunk carries the tail of its neighbour, so ideas that straddle a boundary still land wholly inside at least one retrievable chunk.

**Why ChromaDB over Pinecone for a local project.** Pinecone is a hosted, networked vector database — great at scale, but it needs an account, an API key, network round-trips, and it costs money to keep an index warm. For a single-user portfolio app, ChromaDB runs entirely in-process and persists to a local folder (`./chroma_db`) with zero infrastructure. That means the project clones and runs offline in seconds, and there's nothing to provision or pay for. The code is deliberately structured so swapping in Pinecone later is a one-function change (see *Future work*).

**How the prompt template reduces hallucination.** LLMs answer from their trained-in "parametric" memory by default, which for a document tool means confidently inventing plausible-sounding answers. The template in `build_prompt()` counters this three ways: (1) it restricts the model to the injected context — "use ONLY the following context, do not use prior knowledge"; (2) it gives the model an explicit, sanctioned way *out* — the exact phrase *"I couldn't find that in the document"* — because models hallucinate most when they feel forced to produce *something*; and (3) it forbids guessing outright. Combined with citing only the pages that were actually retrieved, this makes answers auditable rather than trust-me.

**Why a free, provider-pluggable stack.** Every model — the embedder and the LLM — is built through a single factory (`_embeddings()` / `_llm()`) selected by an environment variable, never instantiated inline. That one design choice buys two things. First, it runs for **zero cost**: local `all-MiniLM-L6-v2` embeddings need no API and a free Groq key covers generation, so anyone can clone and run it without a billing setup. Second, it makes the stack a swap, not a rewrite — moving to OpenAI embeddings or Claude is a one-line `.env` edit, and because Groq exposes an OpenAI-compatible API we reach it through the same `ChatOpenAI` client, no extra SDK. The trade-off is honest: a 384-dim local embedder is less powerful than `text-embedding-3-small`, so for a large or highly technical corpus, switching `EMBEDDING_PROVIDER=openai` will measurably improve retrieval — which is exactly what the eval harness below is for.

---

## Evaluation

A RAG demo that only "works when you try it" is untestable. [`eval.py`](eval.py) is an offline harness that scores the pipeline against a small hand-labelled dataset so regressions in chunking, `k`, the embedding model, or the prompt get caught. It separates the two failure modes a single accuracy score would hide — a wrong answer is either a **retrieval** miss (the right page never reached the model) or a **generation** miss (the right page was there and the model still got it wrong):

| Metric | What it measures |
| --- | --- |
| **Retrieval hit-rate @k** | Did the retrieved chunks include a page known to contain the answer? |
| **Answer faithfulness** | Is the generated answer factually correct? Scored by an **LLM-as-judge** (the configured model at temperature 0) against a reference answer, so correct paraphrases pass and keyword-matching false positives don't. |
| **Refusal accuracy** | For questions the document *cannot* answer, did the guardrail correctly refuse instead of hallucinating? |

```bash
# 1. Copy the template and fill in questions about YOUR PDF
cp eval/dataset.example.json eval/dataset.json

# 2. Run the harness
python eval.py --pdf path/to/document.pdf --dataset eval/dataset.json

# add --verbose for per-question detail, or --out results.json to save scores
```

The dataset format (with `expected_pages`, `expected_answer`, and `unanswerable` fields) is documented at the top of [`eval.py`](eval.py) and in [`eval/dataset.example.json`](eval/dataset.example.json).

---

## Future work

- **Swap in Pinecone** — Replace the Chroma calls in `build_vectorstore` / `load_existing_vectorstore` with `langchain-pinecone` to scale beyond a single machine.
- **Multi-turn memory** — Add conversational memory so follow-up questions ("what about the second one?") resolve against earlier turns, e.g. a history-aware retriever that rewrites the query using prior context.
- **Grow the eval set** — Expand `eval/dataset.json` and wire `eval.py --out` into CI so every change reports retrieval and faithfulness deltas.

---

## Project structure

```
pdf-rag-chatbot/
├── app.py              # Streamlit UI only — no business logic
├── rag.py              # RAG pipeline: load, split, embed, store, retrieve, generate
├── eval.py             # offline eval harness: retrieval / faithfulness / refusal
├── eval/
│   └── dataset.example.json   # template Q&A set to copy and fill in
├── requirements.txt    # pinned versions
├── Dockerfile          # container image (layer-cached deps, healthcheck)
├── docker-compose.yml  # one-command run with persistent chroma_db volume
├── .dockerignore       # keeps secrets and caches out of the image
├── .env.example        # provider selection + GROQ_API_KEY (and optional keys)
├── .gitignore          # ignores .env, chroma_db/, venv/, __pycache__/
├── .streamlit/
│   └── config.toml     # base dark theme (custom CSS layered on top in app.py)
└── README.md
```
