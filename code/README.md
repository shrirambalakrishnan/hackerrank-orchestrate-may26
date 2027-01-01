# Support triage agent

Answers support tickets for HackerRank, Claude and Visa using only the articles in `data/`.
For each ticket it writes a response, status, product area, request type and justification.

## How it works

1. `ingestor.py` splits the articles in `data/` into chunks and stores them in a local Qdrant index. Embeddings are made locally, with no API calls.
2. `agent_v1.py` is a LangChain agent using Gemini. It searches the index, reads full articles when needed and records the result.
3. `main.py` runs the agent on each ticket in a CSV file and writes the output CSV.

## Setup

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), and a Google Cloud project with Vertex AI enabled.

This folder must sit inside the repo, next to `data/` and `support_tickets/`. Run every command from inside `code/`.

```
cd code
uv sync
gcloud auth application-default login
```

Create `code/.env` (never commit it):

```
GEMINI_FLASH_LITE=gemini-3.1-flash-lite
GOOGLE_GENAI_USE_VERTEXAI=true
GCP_PROJECT_ID=<your project id>
GOOGLE_CLOUD_PROJECT=<your project id>
GOOGLE_CLOUD_LOCATION=global
```

Build the search index. This is needed once and takes about 30 minutes on a laptop:

```
uv run python ingestor.py
```

## Run

Both runs call Gemini, which is billed to your Google Cloud project, and overwrite the previous output file.

Sample tickets:

```
uv run support-agent 0
```

Reads `support_tickets/sample_support_tickets.csv` and writes `support_tickets/sample_output.csv`.

Actual tickets:

```
uv run support-agent 1
```

Reads `support_tickets/support_tickets.csv` and writes `support_tickets/output.csv`.

## Note

Gemini's wording, and sometimes the status, can vary between runs.
