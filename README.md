# FinBase Customer Support Assistant

FinBase is a retrieval-augmented generation (RAG) assistant for an AI/ML
engineering assignment. It answers questions about six supplied financial
policy PDFs and shows the document, page, and supporting quote for each cited
passage. It reports insufficient evidence when the indexed policies cannot
support an answer.

The React interface supports policy questions, suggested topics, expandable
citations, and follow-ups. Gemini handles conversational messages such as
greetings and questions about the assistant's capabilities.

## Architecture

```mermaid
flowchart TD
    PDF[Six FinBase PDFs] --> Prep[PyMuPDF extraction and chunking]
    Prep --> DocumentEncoder[MiniLM ONNX document embeddings]
    DocumentEncoder --> Index[(Persistent Chroma index)]
    UI[React chat] --> API[FastAPI]
    API --> Intent[Gemini intent classification]
    Intent -->|Conversation| Reply[Chat response]
    Intent -->|Policy question| QueryEncoder[MiniLM ONNX query embedding]
    QueryEncoder --> Search[Cosine similarity search]
    Index --> Search
    Search -->|Candidate passages| Model[Gemini grounded answer]
    Search -->|No eligible passages| Reply
    Model --> Validate[Validate quotes and numerical evidence]
    Validate --> Reply
    Reply --> UI
```

| Component | Implementation |
| --- | --- |
| PDF processing | PyMuPDF extracts page text and detects tables. |
| Chunking | LangChain's recursive splitter works within policy sections and FAQ blocks. The default target is 700 characters with 100 characters of overlap. |
| Embeddings | Pinned `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, using a quantized CPU ONNX model. |
| Vector index | Persistent Chroma collection `finbase_policies_onnx_v1` with cosine distance. |
| Generation | Configurable Google Gemini model via `langchain-google-genai`. Structured output carries intent, answer, and source evidence. |
| API and UI | FastAPI and React 19 with Vite. FastAPI serves the built React UI and API from the same origin. |

### Knowledge base

| File | Topic |
| --- | --- |
| `sample_1.pdf` | Fixed deposits and wealth products |
| `sample_2.pdf` | Payments, UPI, and refunds |
| `sample_3.pdf` | Credit cards |
| `sample_4.pdf` | Savings accounts and banking |
| `sample_5.pdf` | Personal loans |
| `sample_6.pdf` | KYC, compliance, and security |

The indexing command normalizes whitespace, keeps FAQ questions with their
answers where possible, and stores detected table rows as separate passages.
Each chunk carries the PDF filename, page, and category. Section, FAQ ID, and
policy clause are retained when identified. Unchanged chunks reuse their
existing vectors when the index is rebuilt.

For policy questions, the backend retrieves up to five passages and keeps
candidates with cosine distance at most `0.65`. Chat automatically sends up to
20 recent question-and-answer turns. Gemini receives that history for intent
classification and rewrites follow-ups into standalone search queries.
Retrieved passages are sent for policy answer generation
when eligible evidence is available. The backend checks that quotes match
retrieved text, builds citations from stored metadata, and checks that numeric
values in the answer appear in the cited quotes.

The conversation is kept in the current browser tab across refreshes.
Use **New chat** to clear it and start a fresh conversation.

## Local setup

Use Python 3.12 and Node.js 22. The ONNX model in this repository's build
configuration targets an x86-64 CPU with AVX2. The first index build downloads
the pinned model and tokenizer from Hugging Face. Chat requires a working
Gemini API key and access to the configured model.

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv backend/venv
.\backend\venv\Scripts\python.exe -m pip install -r backend/requirements.txt
Copy-Item backend/.env.example backend/.env.local
```

Set `GOOGLE_API_KEY` and `GEMINI_MODEL` in `backend/.env.local`. If that file
already exists, update it in place. Then build the index and the UI:

```powershell
.\backend\venv\Scripts\python.exe -m backend.app.services.vector_store
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\backend\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
```

Open **http://127.0.0.1:8000** for chat and
**http://127.0.0.1:8000/docs** for the API documentation. For frontend
development, run `npm.cmd --prefix frontend run dev` separately. Vite proxies
`/api` requests to port 8000.

On Linux or macOS, use `python3.12` to create the environment,
`backend/venv/bin/python` as the virtual environment interpreter, and `npm`
for the frontend commands. The x86-64 AVX2 requirement applies to this model
build on those platforms too.

| Setting | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Server-side credential for Gemini. |
| `GEMINI_MODEL` | Gemini model ID with structured output support. |
| `FINBASE_VECTOR_STORE_DIR` | Optional process environment variable. Defaults to `backend/vector_store/`. Use the same directory for indexing and serving. |
| `PORT` | Port supplied by Render to the start command. Local examples use port 8000. |

Keep credentials in the backend environment. The repository ignores local
secret files, generated model assets, the Chroma index, and build artifacts.
Rebuild the index after changing the source PDFs. After the first download,
`--local-files-only` lets the index builder use the existing model files.

## API

| Method | Path | Result |
| --- | --- | --- |
| GET | `/api/health` | Returns `{"status":"ok"}` when the HTTP service is up. |
| POST | `/api/chat` | Returns an answer status, answer text, and a list of cited sources. |
| GET | `/docs` | Interactive OpenAPI documentation. |

Example request body for `POST /api/chat`:

```json
{
  "question": "What about after 26 months?",
  "history": [
    {
      "question": "What are the FinBase personal loan foreclosure charges?",
      "answer": "The charge depends on when the loan is closed."
    }
  ]
}
```

`history` is optional and accepts up to 20 turns, with up to 1,000 characters
per question and 3,000 per answer. The current question accepts up to 1,000
characters after trimming whitespace. Responses use `answered`, `conversation`, or
`insufficient_evidence` as their status. An `answered` response includes
sources with `source`, `page`, `quote`, and optional `section` and
`policy_clause` values. Invalid input returns HTTP 422. Service failures
return HTTP 503. Chat requests that exceed the response deadline return HTTP 504.

## Evaluation

The [evaluation fixture](backend/app/evaluation_cases.json) contains 12
supported questions across the six PDFs and three unsupported prompts. For a
retrieval hit, the passage must come from the expected PDF and contain the
expected policy facts according to the fixture's patterns.

| Retrieval metric | Original PyTorch baseline | Quantized ONNX |
| --- | ---: | ---: |
| Supported questions with evidence in the top five | 12/12 | 12/12 |
| Precision@5 | 96.7% | 91.7% |
| Mean reciprocal rank@5 | 0.958 | 0.896 |

Both runs used 1,511 indexed chunks. The quantized runtime preserves top-five
coverage on this fixture and ranks relevant passages lower on some questions.
These measurements cover retrieval. The evaluator also scores saved generated
answers for expected facts, citation checks, evidence coverage, and abstention.
See [evaluation methodology and commands](backend/EVALUATION.md).

```powershell
.\backend\venv\Scripts\python.exe -m backend.app.evaluate --local-files-only
```

## Deploy on Render

Create a Python Web Service and connect the branch in your GitHub repository.
Leave **Root Directory** blank so the build can access `backend/` and
`frontend/`. Set `PYTHON_VERSION` to a Python 3.12 release and use Node.js 22
for the UI build. Add `GOOGLE_API_KEY` and `GEMINI_MODEL` as server environment
variables.

**Build command**

```bash
pip install -r backend/requirements.txt && npm --prefix frontend ci && npm --prefix frontend run build && python -m backend.app.services.vector_store
```

**Start command**

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port "$PORT"
```

Set the health check path to `/api/health`. The build creates the index and
downloads its embedding assets so the server can load them on demand. If
redeploying over the previous PyTorch build, use **Manual Deploy → Clear build
cache & deploy**.

The API starts without loading the embedding model or Chroma. Verify a greeting,
a cited policy answer, and an unsupported question at the public URL. The
first policy request exercises model and index loading. This is the relevant
check for the 512 MiB Render Free memory limit. The quantized build was
verified locally and still needs that check on Render.

## Limitations

- Some PDF currency glyphs and table headers require manual comparison with
  the source. Page-level citations are available even when section metadata
  cannot be identified.
- Similarity scores overlap for supported and unsupported queries. The
  grounding prompt and evidence checks also contribute to abstention.
- A matching quote and numerical evidence can catch some unsupported claims.
  Verifying that every claim follows from its citation still requires review.
- Evaluation is based on a small fixture with repeated policy passages.
  Aggregate live Gemini answer quality has yet to be measured.

## Assignment submission

- Share the **GitHub repository link** and grant the reviewer access if it is private.
- Share the **public URL** of the working app after checking the deployed chat.
- Share a **demo video of five minutes or less** covering the architecture,
  document preparation, model and retrieval choices, evaluation, and a short
  demo of a cited answer and an unsupported question.
