# AgentMesh

**A multi-agent research assistant that plans, researches, and synthesizes — with retrieval-augmented generation and citations, out of the box, with zero API keys.**

You ask a research question. A **planner** agent breaks it into focused sub-questions. A fleet of **researcher** agents each investigate one sub-question by retrieving evidence from a local vector index (real RAG, no external services). A **synthesizer** agent merges every sub-answer into one coherent, cited report. The whole trace streams to the browser so you can watch the agents work.

It runs **completely offline** the moment you clone it — a deterministic heuristic engine stands in for the LLM until you add an `ANTHROPIC_API_KEY`, at which point every agent transparently upgrades to real Claude reasoning with no code changes.

---

## Features

- **Multi-agent orchestration** — planner → N researchers → synthesizer, coordinated by a single `Orchestrator`, with a full step-by-step trace (see `app/agents/orchestrator.py`).
- **Real RAG, no external services** — an in-memory, numpy-based cosine-similarity vector store (`app/rag/vector_store.py`) over a hashing-trick text embedder (`app/rag/embeddings.py`). No ChromaDB/Pinecone/pgvector to stand up, no embeddings API to call.
- **Pluggable research tools** — each researcher is handed one `ResearchTool`: local document retrieval, or a clearly-labeled web-search stub that's a drop-in seam for a real search API (`app/rag/tools.py`).
- **Provider-agnostic LLM layer** — every agent talks to an `LLMClient` protocol (`app/llm/base.py`). `MockLLMClient` gives deterministic, offline extractive/template answers; `AnthropicClient` calls real Claude. `app/llm/factory.py` picks one based on whether `ANTHROPIC_API_KEY` is set — nothing else in the app knows or cares which one it got.
- **Citations back to source chunks** — every claim in the final report is tagged `[1]`, `[2]`, ... and resolves to a real chunk of a real document, with a similarity score.
- **Streaming trace UI** — a dependency-free HTML/JS frontend renders the planner → researcher → synthesizer trace as it streams in over NDJSON, ending in the final markdown report.
- **Meaningful test coverage** — 50+ pytest tests across retrieval, chunking, decomposition, citation renumbering, and the API layer (see [Tests](#tests)).

## Architecture

```mermaid
flowchart TB
    U["User question"] --> API["POST /api/research (or /research/stream)"]
    API --> ORCH["Orchestrator"]

    ORCH --> P["Planner agent"]
    P -->|"sub-questions"| R1["Researcher agent 1"]
    P -->|"sub-questions"| R2["Researcher agent 2"]
    P -->|"sub-questions"| R3["Researcher agent N"]

    R1 --> TOOL["ResearchTool"]
    R2 --> TOOL
    R3 --> TOOL
    TOOL --> VS["VectorStore\n(numpy cosine similarity)"]
    VS --> DOCS["data/sample_docs/*.md"]

    R1 -->|"cited sub-answer"| SYN["Synthesizer agent"]
    R2 -->|"cited sub-answer"| SYN
    R3 -->|"cited sub-answer"| SYN
    SYN --> REPORT["Final report + citations"]
    REPORT --> UI["Static frontend\n(trace + report)"]

    LLM["LLMClient"] -.-> P
    LLM -.-> R1
    LLM -.-> R2
    LLM -.-> R3
    LLM -.-> SYN
    KEY{"ANTHROPIC_API_KEY set?"} -->|"yes"| LIVE["AnthropicClient (real Claude)"]
    KEY -->|"no"| MOCK["MockLLMClient (offline heuristics)"]
    LIVE -.-> LLM
    MOCK -.-> LLM
```

Every agent depends only on the `LLMClient` protocol and (for researchers) the `ResearchTool` protocol — never on a concrete provider. That's what makes the mock/live swap and the local-docs/web-search swap both zero-code-change, dependency-injected seams rather than `if` statements scattered through the app.

## Quickstart

Requires Python 3.11+.

```bash
git clone <this-repo-url> agentmesh
cd agentmesh

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt

uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** and ask a question. No API key, no external database, no Docker required — the app builds its vector index from `data/sample_docs/` at startup and answers using the offline heuristic engine.

### Screenshot

*(Add a screenshot of the running app here — e.g. `docs/screenshot.png` — showing a question, the live agent trace, and the final cited report.)*

## How it works

1. **Planner** (`app/agents/planner.py`) takes the research question and asks the LLM to decompose it into a small number of focused, non-overlapping sub-questions. It parses a numbered-list response; if the response is missing or malformed, it falls back to a deterministic template-based heuristic (`app/agents/heuristics.py::decompose_question`) so a flaky model output never breaks the pipeline.
2. **Researchers** (`app/agents/researcher.py`) — one per sub-question — call their `ResearchTool.search(subquestion)` to retrieve the most relevant evidence chunks (via cosine similarity over the hashing-trick embeddings), then ask the LLM to write a concise answer *grounded only in that evidence*, with inline `[n]` citation markers.
3. **Synthesizer** (`app/agents/synthesizer.py`) collects every researcher's sub-answer, renumbers their citations into one globally unique sequence (each researcher numbers its own evidence starting at `[1]`, so naive concatenation would collide), and asks the LLM to weave them into one coherent markdown report with an intro, thematic sections, and a conclusion — preserving every citation marker.
4. The **Orchestrator** (`app/agents/orchestrator.py`) wires all three agents together, times each step, and exposes both a synchronous `run()` (one JSON payload — used by `/api/research` and the tests) and a streaming `run_stream()` (yields each step as it completes — used by `/api/research/stream` for the live UI).

### The offline mode

`MockLLMClient` (`app/llm/mock_client.py`) is not a stub that returns placeholder text — it implements real, deterministic logic for each agent's task by parsing the same structured prompts a real LLM would receive (see `app/agents/prompts.py`) and answering with:

- **Decomposition**: the template-based heuristic in `app/agents/heuristics.py`.
- **Extractive answering**: scores each evidence sentence by lexical (Jaccard) overlap with the sub-question and stitches the top-scoring sentences together with citations (`app/agents/heuristics.py::extractive_answer`).
- **Synthesis**: assembles the cited sub-answers into a structured markdown report.

Same input always produces the same output — no randomness, no network calls — which is also what makes it possible to unit test the "reasoning" logic directly, without mocking an LLM API at all.

## Adding your own documents

Drop additional `.md` or `.txt` files into `data/sample_docs/` — that's it. `app/rag/vector_store.py::load_documents_from_dir` picks up every file in that directory at startup, chunks it (paragraph-aware, with overlap), embeds each chunk, and adds it to the searchable index. The first `#` heading in a file becomes its title.

To point at a different corpus entirely, either replace the contents of `data/sample_docs/`, or edit `SAMPLE_DOCS_DIR` in `app/main.py` to point elsewhere.

## Plugging in a real Anthropic API key

By default there's nothing to configure. To upgrade to live Claude reasoning:

```bash
cp .env.example .env
# edit .env and set:
#   ANTHROPIC_API_KEY=sk-ant-...
export $(grep -v '^#' .env | xargs)   # or use a tool like `direnv`/`python-dotenv`

uvicorn app.main:app --reload
```

`app/llm/factory.py::get_llm_client()` detects the key at startup and constructs an `AnthropicClient` (`app/llm/anthropic_client.py`) instead of `MockLLMClient` — every agent gets noticeably better reasoning, decomposition, and prose, with no other change anywhere in the app. If key construction fails for any reason, the app logs a warning and falls back to the offline mode rather than crashing.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Backend status: which `LLMClient` is active, whether it's live, and corpus stats. |
| `/api/research` | POST | Runs the full pipeline synchronously; returns the complete trace + final cited report as one JSON payload. |
| `/api/research/stream` | POST | Same pipeline, streamed as newline-delimited JSON (one trace step per line) — what the frontend uses. |

Request body for both research endpoints:

```json
{
  "question": "What are the tradeoffs between consistency and availability?",
  "num_subquestions": 3,
  "top_k": 4,
  "tool": "local_docs"
}
```

`tool` is `"local_docs"` (RAG over `data/sample_docs/`) or `"web_stub"` (the no-op web-search placeholder).

Interactive OpenAPI docs are available at `/docs` when running against the real `fastapi` package.

## Tests

```bash
pytest
```

50+ tests across:

- `tests/test_vector_store.py` — the hashing embedder, paragraph-aware chunking, and vector-store cosine-similarity search (including that a real query against the shipped corpus retrieves the topically correct document).
- `tests/test_planner.py` — the deterministic sub-question decomposition heuristic, numbered-list parsing, and `PlannerAgent`'s fallback behavior when the LLM output doesn't parse.
- `tests/test_researcher_synthesizer.py` — grounded/cited researcher answers (including the empty-evidence case), and the synthesizer's cross-researcher citation renumbering.
- `tests/test_api.py` — FastAPI `TestClient` coverage of `/api/health`, `/api/research`, `/api/research/stream`, validation errors, and the static frontend.

## Running with Docker

```bash
docker compose up --build
```

or plain Docker:

```bash
docker build -t agentmesh .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... agentmesh   # key optional
```

## Project layout

```
app/
  main.py                  FastAPI app, routes, static file serving
  schemas.py                Pydantic request/response models
  agents/
    orchestrator.py         Wires planner -> researchers -> synthesizer, builds the trace
    planner.py               Question decomposition
    researcher.py            Sub-question investigation via a ResearchTool
    synthesizer.py           Merges findings into one cited report
    heuristics.py             Pure, dependency-free offline reasoning logic
    prompts.py                 Structured prompt builders shared by all agents
  llm/
    base.py                  LLMClient protocol
    mock_client.py            Deterministic offline implementation
    anthropic_client.py       Real Claude implementation
    factory.py                 Picks mock vs. live based on ANTHROPIC_API_KEY
  rag/
    vector_store.py          Chunking + numpy cosine-similarity index
    embeddings.py             Dependency-free hashing-trick text embedder
    tools.py                  ResearchTool protocol: DocumentRetrievalTool, WebSearchStubTool
  static/
    index.html                 Frontend: ask a question, watch the trace, read the report
data/
  sample_docs/                8 markdown docs on distributed systems fundamentals
tests/                        pytest suite (see above)
.github/workflows/ci.yml       GitHub Actions: pip install + pytest on push/PR
Dockerfile, docker-compose.yml
```

## Design notes / limitations

- The default embedder is a hashing-trick bag-of-words model, not a trained semantic embedding model — it's chosen deliberately so the project needs zero external services and zero downloads to run. It captures lexical/topical overlap well (which is what a small, coherent demo corpus needs) but won't do deep semantic matching across paraphrases the way a trained model would. Swapping in `sentence-transformers` or an embeddings API is a localized change behind the same `embed(text) -> np.ndarray` interface.
- Researcher agents run sequentially in the current orchestrator for simplicity and a clean streaming trace; `Orchestrator.run_stream` is written as an async generator specifically so it's a natural seam to parallelize with `asyncio.gather` later without touching the API layer.
- `WebSearchStubTool` is intentionally a labeled placeholder, not a fake search integration — see `app/rag/tools.py` for the `ResearchTool` protocol a real search API implementation would satisfy.

## License

MIT — see [LICENSE](LICENSE).
