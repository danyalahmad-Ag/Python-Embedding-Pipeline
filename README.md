# Candidate Embedding Pipeline

A simple Python pipeline that fetches candidates from a paginated API, creates
OpenAI embeddings with `text-embedding-3-large`, and upserts them into Pinecone.

## What It Does

For each candidate, the pipeline builds labeled embedding text:

```text
Skills: React, Node.js, AWS
Job Title: Full Stack Developer
Summary: Led team of 5, built microservices...
```

The text is capped at 2000 characters, embedded with 1024 dimensions, and stored
in the Pinecone index. Each record gets a simple sequential id (e.g. `0001`),
the embedding as `values`, and metadata: `candidate_id`, `job_uid`,
`employer_id`, `title`, `skills`, and `score`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your OpenAI, Bubble/API, and Pinecone values.

Required environment variables:

- `OPENAI_API_KEY`
- `CANDIDATES_API_URL`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`

Optional environment variables:

- `BUBBLE_API_TOKEN`
- `BACKEND_REPORT_URL` and `BACKEND_API_TOKEN` (to report inserted ids back)
- `PAGE_SIZE`, default `50`
- `UPSERT_BATCH_SIZE`, default `100`
- `MAX_RETRIES`, default `3`
- `REQUEST_TIMEOUT`, default `120`
- `LOG_LEVEL`, default `INFO`
- `ID_COUNTER_FILE`, default `pinecone_id_counter.txt`

## Run

```bash
python candidate_embedding_pipeline.py
```

To verify API pagination and candidate parsing without calling OpenAI or
Pinecone:

```bash
python candidate_embedding_pipeline.py --dry-run
```

## Embed From JSONL (manual upload)

If you have candidate data as a local file instead of the API, use one JSON
object per line (JSONL). Field names supported per line:

- Candidate ID: `unique id` (or `_id`) → stored as `candidate_id` in Pinecone
- Job ID: `Related Job` → stored as `job_uid` in Pinecone
- Skills: `Lof Skill` (list or comma-separated string)
- Job title: `Job Title`, `Current Role`, or `job_title`
- Summary: `Resume Summary`
- Employer ID: `employer_id`, `Employer ID`, or `Related Company`
- Score: `Score` (number or string)

```bash
python embed_from_jsonl.py your_candidates.jsonl
python embed_from_jsonl.py your_candidates.jsonl --dry-run
```

Uses the same Pinecone index, sequential ids (`pinecone_id_counter.txt`),
labeled embedding text, metadata, and draft-skipping rules as the main pipeline.

## Search By Metadata

Search stored candidates without the Pinecone console:

```bash
python search.py --employer-id 1742644594132x755748087246356500
python search.py --employer-id <id> --min-score 70
python search.py --candidate-id <id>
python search.py --job-uid <id> --limit 50
```

Filters combine with AND. Values are trimmed of whitespace automatically.

## Candidate Search Chatbot (Bubble → FastAPI)

### Recommended next steps

1. **Deploy this API** (Railway/Render/AWS) so Bubble has a public URL.
2. **Share API contract with Bubble team** — they wire API Connector first.
3. **Bubble builds UI** — chat input, message list, session storage in Bubble.
4. **Test together** — Bubble sends a message, API returns `answer` + `candidates`.

You do **not** need a separate Python frontend. Bubble is the frontend.

### Filter rules (important for Bubble team)

| Bubble sends | Pinecone filter | Scope |
|---|---|---|
| `employer_id` only | `employer_id = X` | `all_jobs` |
| `employer_id` + `job_id` | `employer_id = X` AND `job_uid = job_id` | `single_job` |

- `employer_id` is **always required**
- `job_id` is **optional** — omit it on the all-jobs view
- Bubble's `job_id` maps to Pinecone metadata field `job_uid`

Example Pinecone record (your sample):

```json
{
  "candidate_id": "1780945579559x369334798130348000",
  "employer_id": "1742644594132x755748087246356500",
  "job_uid": "1779806994765x369725051328528400",
  "title": "Full Stack Developer (MERN)",
  "skills": ["React", "Node.js", "..."],
  "score": 72
}
```

**Flow:** embed question → Pinecone KNN → LLM answer → JSON back to Bubble.

```bash
pip install -r requirements.txt
python candidate_chatbot.py
```

Server runs at `http://localhost:8000`. Interactive docs at `/docs`.

### Bubble API Connector examples

**View A — all jobs for employer:**

```http
POST https://your-api.example.com/chat
Content-Type: application/json

{
  "session_id": "<bubble_session_id>",
  "message": "Find React developers with strong backend skills",
  "employer_id": "1742644594132x755748087246356500",
  "history": []
}
```

**View B — single job:**

```http
POST https://your-api.example.com/chat
Content-Type: application/json

{
  "session_id": "<bubble_session_id>",
  "message": "Who are the strongest backend candidates?",
  "employer_id": "1742644594132x755748087246356500",
  "job_id": "1779806994765x369725051328528400",
  "history": []
}
```

Or use path shortcut: `POST /chat/job/{job_id}` with the same JSON body.

**Response shape:**

```json
{
  "session_id": "...",
  "answer": "Based on the candidates...",
  "candidates": [
    {
      "pinecone_id": "4710",
      "candidate_id": "1762965830390x...",
      "score": 0.87,
      "title": "Software Engineer Intern",
      "skills": ["React", "Python"],
      "job_uid": "...",
      "employer_id": "...",
      "match_score": 76
    }
  ],
  "scope": "all_jobs",
  "filters_applied": {"employer_id": "..."}
}
```

## Candidate Fields (Bubble `candidate_for_vector`)

The API returns 50 records per page under `response.Applications`. The script
maps these Bubble fields:

- Candidate ID: `_id`
- Skills: `Lof Skill` (list)
- Job title: `Current Role`
- Summary: `Resume Summary` (falls back to `Work Summary - AI`)
- Job UID: `Related Job`
- Employer ID: `Related Company`
- Score: `Score`

Records without any skills/title/summary text (e.g. draft applications) are
skipped. Candidates whose `candidate_id` already exists in Pinecone are skipped
to avoid duplicates. Failed batches are written to `failed_candidates.jsonl`
after retries are exhausted.
