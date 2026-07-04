# RAG Studium Assistant

An **agentic RAG study planner**  
A student chats in natural language; the system returns a rule-valid, semester-by-semester study plan with citations, answers content questions about modules, and supports what-if edits.

**Core principle — "LLM for judgement, code for guarantees":** degree rules
(ECTS, mandatory modules, track requirements) are enforced by a deterministic
Python planner, never by the LLM. The LLM understands the request, retrieves,
orchestrates tools, and explains.

## Architecture

```
                       n8n  (AI Agent + memory + routing)
  student ──chat──►  ├─ semantic_search ─┐
                     ├─ build_plan        ├─► FastAPI (deterministic planner)
                     ├─ validate_plan     │
                     ├─ query_modules ────┘
                     └─ handbook search ──► Qdrant Cloud (vector retrieval)

  Offline (once):  PDF ─► chunks.json / modules.json ─► build_index.py ─► Qdrant
```

- **Qdrant Cloud** — shared vector index (built once, everyone queries it).
- **Gemini** — embeddings (`gemini-embedding-001`) + agent chat model.
- **FastAPI** — the planner/validator tools.
- **n8n** — the agent workflow (the framework requirement).

## Prerequisites

- Python 3.12 (a conda/venv environment)
- n8n (self-hosted, e.g. via Docker)
- Accounts/keys: **Qdrant Cloud**, **Gemini** (Google AI Studio), optionally **DeepSeek**

## Data Preparation

### Gold Answer
Manually created 20 queries for each Module Handbook in the following format:

```
{
    "query_id": "q0001",
    "question": "How many credits does Economic Research have?",
    "gold_handbook": "eco_modules",
    "gold_module": ["WP 6", "WP 8", "WP 12"],
    "gold_answer": "It depends on which specific economic research course you're going to take. Advanced Economic Research Methods has 6 ECTS, Studies in Economic Research has 12 ECTS, and Advanced Economic Research Applications has 6 ECTS.",
    "type": "ambiguous",
    "answerable": true
}
```

Each query includes a `gold_handbook` referring to the related Module Handbook, a `gold_module` containing the modules that 
should be retrieved to answer the question, and a `gold_answer` that the Large Language Model should generate.

Query types are equally distributed among "ambiguous", "lookup", "multi-modules", "phrasing/acronym" and "unanswerable",
which allow us to detect different error types that an agentic RAG system could produce.

A RAG system are not allowed to answer questions beyond its knowledge base. For queries whose `answerable` is false, the system 
should not generate any answer.


## Experiments

### 1. Configure secrets — create `.env` in the project root

Create a file named `.env` (it is gitignored — never commit it) with:

| Variable | What it is |
|---|---|
| `QDRANT_URL` | Your Qdrant Cloud cluster URL, e.g. `https://xxx.cloud.qdrant.io:6333` |
| `QDRANT_API_KEY` | Qdrant Cloud API key |
| `GEMINI_API_KEY` | Google Gemini API key (embeddings + agent) |
| `GEMINI_MODEL` | Agent chat model, e.g. `gemini-2.5-flash` |
| `DEEPSEEK_API_KEY` | (optional) only if the agent/tools still call DeepSeek |

```
QDRANT_URL=https://your-cluster.cloud.qdrant.io:6333
QDRANT_API_KEY=...
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash
DEEPSEEK_API_KEY=...
```

> Get a free Qdrant cluster at https://cloud.qdrant.io and a Gemini key at
> https://aistudio.google.com/apikey .
> values so everyone queries the same index.

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the vector index (ONCE per shared Qdrant cluster)

Embeds the handbook modules and uploads them to Qdrant Cloud. Only one teammate
needs to run this; everyone else just queries the result.

```bash
python -m src.build_index
# -> Done: 61 modules in Qdrant 'modules_stats', dim=3072
```

### 4. Run the FastAPI planning service

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 5. Run n8n and import the workflow

1. Start n8n (e.g. `docker start n8n-n8n-1`) → open http://localhost:5678
2. Import the workflow JSON from `n8n/` (export your current workflow there).
3. Set the credentials in n8n:
   - **Qdrant** → the `QDRANT_URL` + `QDRANT_API_KEY` above
   - **Google Gemini** → your Gemini key (chat model **and** the embeddings node)
   - **DeepSeek** (OpenAI-compatible, base URL `https://api.deepseek.com/v1`) if used
4. The HTTP tool nodes call FastAPI at `http://host.docker.internal:8000`. 
Make sure FastAPI runs with
   `--host 0.0.0.0` so the container can reach it.
5. **The embeddings node must use `gemini-embedding-001`** — the same model used
   to build the index (dimension 3072), or retrieval will fail.

### 6. Try it

In the n8n chat:
- *"What does the Statistical Modelling module cover?"* — content Q&A (retrieval)
- *"Plan a Machine Learning track, I'm into causal inference"* — full study plan
- *"Remove WP 8 from my plan"* — what-if edit (validated)

### Notes

- Re-run `python -m src.build_index` whenever the handbook data changes.
- Offline data pipeline lives in `src/` (`chunk.py`, `extract.py`) → `data/`.
- Design rationale: see `DESIGN_DECISIONS.md` and `PROJECT_ROADMAP.md`.
