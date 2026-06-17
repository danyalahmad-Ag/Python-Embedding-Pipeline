"""Employer candidate search chatbot backed by Pinecone + OpenAI.

Bubble calls this API with the employer message. The service embeds the query,
searches the Pinecone index, and uses an LLM to produce a grounded answer.

Query flow:
  1. Employer message arrives from Bubble (employer_id required, job_id optional)
  2. Embed question (text-embedding-3-large, 1024d)
  3. KNN search in Pinecone filtered by employer_id, and job_uid when job_id sent
  4. LLM refines top matches into a natural-language answer
  5. JSON response returned to Bubble (session/history stored in Bubble)

Filter rules:
  - employer_id only     → all candidates for that employer
  - employer_id + job_id → only candidates matching both (job_id → metadata job_uid)
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pinecone import Pinecone
from pydantic import BaseModel, Field

from candidate_embedding_pipeline import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    DEFAULT_MAX_RETRIES,
    retry_call,
)

load_dotenv()
logger = logging.getLogger("candidate_chatbot")

DEFAULT_TOP_K = 10
DEFAULT_CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a hiring assistant helping an employer explore candidates from their applicant pool.

The candidate list in each turn was already retrieved by semantic search (Pinecone KNN). Your job is to summarize and rank those results — not to re-filter or reject them.

Rules:
1. When one or more candidates are provided, ALWAYS present them. Never respond with "no candidates found", "I couldn't find anyone", or similar unless the context explicitly says no candidates were retrieved.
2. Partial matches count as matches. If a candidate is only loosely related to the question, still include them — label stronger fits first, then weaker ones as "related" or "partial" matches.
3. Use ONLY facts from the candidate context (id, title, skills, score, similarity). Do not invent names, employers, universities, or experience.
4. When relevance is unclear, explain briefly why each candidate might still be worth reviewing (shared skills, title overlap, high match score).
5. Only say no candidates were found when the context is literally empty ("No candidates found").
6. Be concise. Lead with the best fits; mention titles, key skills, and scores."""

EMPTY_REJECTION_PHRASES = (
    "no candidates",
    "no matching",
    "couldn't find",
    "could not find",
    "don't have any",
    "do not have any",
    "unable to find",
    "none of the candidates",
    "no relevant",
    "cannot find",
    "can't find",
    "not find any",
    "didn't find",
    "did not find",
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Bubble session id (stored in Bubble).")
    message: str = Field(..., min_length=1, description="Employer chat message.")
    employer_id: str = Field(..., min_length=1, description="Required. Bubble employer/company id.")
    job_id: str | None = Field(
        None,
        description="Optional. When set, search is limited to this job (maps to Pinecone job_uid).",
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Prior turns from Bubble session (optional).",
    )
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)


class CandidateMatch(BaseModel):
    pinecone_id: str
    candidate_id: str
    score: float
    title: str | None = None
    skills: list[str] | str | None = None
    job_uid: str | None = None
    employer_id: str | None = None
    match_score: int | float | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    candidates: list[CandidateMatch]
    scope: str
    filters_applied: dict[str, str]


app = FastAPI(
    title="Candidate Search Chatbot",
    description="Embed employer queries, search Pinecone, refine with LLM.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_openai_client: OpenAI | None = None
_pinecone_index: Any | None = None


def get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def get_pinecone_index() -> Any:
    global _pinecone_index
    if _pinecone_index is None:
        api_key = os.getenv("PINECONE_API_KEY")
        index_name = os.getenv("PINECONE_INDEX_NAME")
        if not api_key or not index_name:
            raise RuntimeError("PINECONE_API_KEY and PINECONE_INDEX_NAME are required")
        _pinecone_index = Pinecone(api_key=api_key).Index(index_name)
    return _pinecone_index


def embed_query(text: str) -> list[float]:
    client = get_openai_client()
    max_retries = int(os.getenv("MAX_RETRIES", DEFAULT_MAX_RETRIES))

    def request_embedding() -> Any:
        return client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
            dimensions=EMBEDDING_DIMENSIONS,
        )

    response = retry_call("Embed chat query", max_retries, request_embedding)
    return response.data[0].embedding


def resolve_job_id(request: ChatRequest) -> str | None:
    job_id = (request.job_id or "").strip()
    return job_id or None


def resolve_scope(request: ChatRequest) -> Literal["all_jobs", "single_job"]:
    return "single_job" if resolve_job_id(request) else "all_jobs"


def build_pinecone_filter(employer_id: str, job_id: str | None) -> dict[str, Any]:
    """Always filter by employer_id. Add job_uid when job_id is provided."""
    filters: dict[str, Any] = {"employer_id": employer_id.strip()}
    if job_id:
        filters["job_uid"] = job_id
    return filters


def search_candidates(request: ChatRequest) -> list[CandidateMatch]:
    employer_id = request.employer_id.strip()
    job_id = resolve_job_id(request)
    query_vector = embed_query(request.message)
    pinecone_filter = build_pinecone_filter(employer_id, job_id)
    index = get_pinecone_index()

    result = index.query(
        vector=query_vector,
        top_k=request.top_k,
        include_metadata=True,
        filter=pinecone_filter,
    )
    matches = result.get("matches", []) if isinstance(result, dict) else result.matches

    candidates: list[CandidateMatch] = []
    for match in matches:
        metadata = match["metadata"] if isinstance(match, dict) else match.metadata
        match_id = match["id"] if isinstance(match, dict) else match.id
        score = match["score"] if isinstance(match, dict) else match.score
        candidates.append(
            CandidateMatch(
                pinecone_id=str(match_id),
                candidate_id=str(metadata.get("candidate_id", "")),
                score=float(score),
                title=metadata.get("title"),
                skills=metadata.get("skills"),
                job_uid=metadata.get("job_uid"),
                employer_id=metadata.get("employer_id"),
                match_score=metadata.get("score"),
            )
        )
    return candidates


def format_candidate_context(candidates: list[CandidateMatch]) -> str:
    if not candidates:
        return "No candidates found."

    lines: list[str] = [
        f"{len(candidates)} candidate(s) retrieved by semantic search (pre-ranked by relevance):",
        "",
    ]
    for index, candidate in enumerate(candidates, start=1):
        skills = candidate.skills
        if isinstance(skills, list):
            skills_text = ", ".join(skills)
        else:
            skills_text = str(skills or "")
        lines.append(
            f"Candidate {index}: id={candidate.candidate_id} | "
            f"title={candidate.title or 'N/A'} | "
            f"skills={skills_text or 'N/A'} | "
            f"score={candidate.match_score or 'N/A'} | "
            f"similarity={candidate.score:.3f}"
        )
    return "\n".join(lines)


def format_skills(skills: list[str] | str | None) -> str:
    if isinstance(skills, list):
        return ", ".join(skills[:8])
    return str(skills or "N/A")


def build_fallback_answer(message: str, candidates: list[CandidateMatch]) -> str:
    if not candidates:
        return (
            "No candidates were found in your pool for this search. "
            "Try broadening your criteria or checking a different job."
        )

    lines = [
        f"Here are the closest matches for your query: \"{message}\"",
        "",
    ]
    for index, candidate in enumerate(candidates, start=1):
        title = candidate.title or "Candidate"
        lines.append(
            f"{index}. **{title}** — "
            f"skills: {format_skills(candidate.skills)} | "
            f"match score: {candidate.match_score or 'N/A'} | "
            f"similarity: {candidate.score:.3f}"
        )
    lines.extend(
        [
            "",
            "These candidates were retrieved by semantic search and may include partial matches.",
        ]
    )
    return "\n".join(lines)


def looks_like_empty_rejection(answer: str) -> bool:
    normalized = answer.strip().lower()
    if not normalized:
        return True
    return any(phrase in normalized for phrase in EMPTY_REJECTION_PHRASES)


def generate_answer(request: ChatRequest, candidates: list[CandidateMatch]) -> str:
    if not candidates:
        return build_fallback_answer(request.message, candidates)

    client = get_openai_client()
    chat_model = os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL)
    context = format_candidate_context(candidates)

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in request.history[-10:]:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Candidate context:\n{context}\n\n"
                f"Employer question: {request.message}\n\n"
                "Instructions: Summarize ALL candidates above. Do not exclude partial matches. "
                "Say no results only if the context is empty."
            ),
        }
    )

    max_retries = int(os.getenv("MAX_RETRIES", DEFAULT_MAX_RETRIES))

    def request_completion() -> Any:
        return client.chat.completions.create(
            model=chat_model,
            messages=messages,
            temperature=0.2,
        )

    response = retry_call("Generate chat answer", max_retries, request_completion)
    answer = response.choices[0].message.content or ""

    if looks_like_empty_rejection(answer):
        logger.info("LLM returned empty rejection despite %d candidates; using fallback", len(candidates))
        return build_fallback_answer(request.message, candidates)

    return answer


def run_chat(request: ChatRequest) -> ChatResponse:
    employer_id = request.employer_id.strip()
    job_id = resolve_job_id(request)
    scope = resolve_scope(request)

    candidates = search_candidates(request)
    answer = generate_answer(request, candidates)
    filters_applied = build_pinecone_filter(employer_id, job_id)

    return ChatResponse(
        session_id=request.session_id,
        answer=answer,
        candidates=candidates,
        scope=scope,
        filters_applied={key: str(value) for key, value in filters_applied.items()},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Main endpoint for Bubble API Connector."""
    logger.info(
        "Chat request session=%s employer=%s job=%s scope=%s",
        request.session_id,
        request.employer_id,
        resolve_job_id(request),
        resolve_scope(request),
    )
    return run_chat(request)


@app.post("/chat/all-jobs", response_model=ChatResponse)
def chat_all_jobs(request: ChatRequest) -> ChatResponse:
    """View A — all candidates for this employer (no job_id filter)."""
    request.job_id = None
    return run_chat(request)


@app.post("/chat/job/{job_id}", response_model=ChatResponse)
def chat_single_job(job_id: str, request: ChatRequest) -> ChatResponse:
    """View B — candidates for this employer within one job."""
    request.job_id = job_id
    return run_chat(request)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    uvicorn.run(
        "candidate_chatbot:app",
        host=os.getenv("CHAT_HOST", "0.0.0.0"),
        port=int(os.getenv("CHAT_PORT", "8000")),
        reload=os.getenv("CHAT_RELOAD", "false").lower() == "true",
    )
