"""Build and upsert OpenAI embeddings for candidate records.

The script fetches candidates from a paginated API, creates labeled text for
each candidate, embeds it with OpenAI, and upserts vectors into Pinecone.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone


EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 1024
MAX_EMBEDDING_TEXT_CHARS = 2000
DEFAULT_PAGE_SIZE = 50
DEFAULT_BATCH_SIZE = 100
DEFAULT_MAX_RETRIES = 3
DEFAULT_REQUEST_TIMEOUT = 120
ID_PAD_WIDTH = 4
DEFAULT_ID_COUNTER_FILE = "pinecone_id_counter.txt"

logger = logging.getLogger("candidate_embedding_pipeline")


@dataclass(frozen=True)
class Settings:
    candidates_url: str
    bubble_api_token: str | None
    pinecone_api_key: str
    pinecone_index_name: str
    backend_report_url: str | None = None
    backend_api_token: str | None = None
    id_counter_file: str = DEFAULT_ID_COUNTER_FILE
    page_size: int = DEFAULT_PAGE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    max_retries: int = DEFAULT_MAX_RETRIES
    request_timeout: int = DEFAULT_REQUEST_TIMEOUT

    @classmethod
    def from_env(cls, dry_run: bool = False) -> "Settings":
        required = {
            "CANDIDATES_API_URL": os.getenv("CANDIDATES_API_URL"),
        }
        if not dry_run:
            required.update(
                {
                    "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
                    "PINECONE_API_KEY": os.getenv("PINECONE_API_KEY"),
                    "PINECONE_INDEX_NAME": os.getenv("PINECONE_INDEX_NAME"),
                }
            )

        missing = [key for key, value in required.items() if not value]
        if missing:
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

        return cls(
            candidates_url=required["CANDIDATES_API_URL"] or "",
            bubble_api_token=os.getenv("BUBBLE_API_TOKEN"),
            pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
            pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", ""),
            backend_report_url=os.getenv("BACKEND_REPORT_URL"),
            backend_api_token=os.getenv("BACKEND_API_TOKEN"),
            id_counter_file=os.getenv("ID_COUNTER_FILE", DEFAULT_ID_COUNTER_FILE),
            page_size=int(os.getenv("PAGE_SIZE", DEFAULT_PAGE_SIZE)),
            batch_size=int(os.getenv("UPSERT_BATCH_SIZE", DEFAULT_BATCH_SIZE)),
            max_retries=int(os.getenv("MAX_RETRIES", DEFAULT_MAX_RETRIES)),
            request_timeout=int(os.getenv("REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT)),
        )


def configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def retry_call(operation_name: str, max_retries: int, func: Any) -> Any:
    """Run a callable with exponential backoff."""
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - log and retry external service failures.
            last_error = exc
            if attempt == max_retries:
                break

            sleep_seconds = min(2 ** (attempt - 1), 30)
            logger.warning(
                "%s failed on attempt %s/%s: %s. Retrying in %ss",
                operation_name,
                attempt,
                max_retries,
                exc,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(f"{operation_name} failed after {max_retries} attempts") from last_error


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def get_skills(candidate: dict[str, Any]) -> Any:
    """Return the raw skills value from the Bubble record."""
    return candidate.get("Lof Skill") or candidate.get("skills")


def get_title(candidate: dict[str, Any]) -> str:
    return normalize_text(
        candidate.get("Job Title")
        or candidate.get("Current Role")
        or candidate.get("job_title")
        or candidate.get("title")
    )


def get_employer_id(candidate: dict[str, Any]) -> str:
    return normalize_text(
        candidate.get("employer_id")
        or candidate.get("Employer ID")
        or candidate.get("Related Company")
    )


def get_summary(candidate: dict[str, Any]) -> str:
    return normalize_text(
        candidate.get("Resume Summary")
        or candidate.get("Work Summary - AI")
        or candidate.get("summary")
    )


def build_embedding_text(candidate: dict[str, Any]) -> str:
    """Build labeled embedding input so the model can distinguish fields."""
    sections = [
        ("Skills", normalize_text(get_skills(candidate))),
        ("Job Title", get_title(candidate)),
        ("Summary", get_summary(candidate)),
    ]
    text = "\n".join(f"{label}: {value}" for label, value in sections if value)
    return text[:MAX_EMBEDDING_TEXT_CHARS]


def get_job_uid(candidate: dict[str, Any]) -> str:
    """Bubble export: Related Job is the job id."""
    return normalize_text(candidate.get("Related Job") or candidate.get("job_uid") or candidate.get("job_id"))


def get_candidate_id(candidate: dict[str, Any]) -> str:
    """Bubble export: unique id is the candidate id."""
    candidate_id = (
        candidate.get("unique id")
        or candidate.get("_id")
        or candidate.get("candidate_id")
        or candidate.get("id")
        or candidate.get("uid")
    )
    if not candidate_id:
        raise ValueError("Candidate record is missing _id/unique id/candidate_id/id/uid")
    return str(candidate_id)


def build_metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "candidate_id": get_candidate_id(candidate),
        "job_uid": get_job_uid(candidate),
        "employer_id": get_employer_id(candidate),
        "title": get_title(candidate),
    }

    skills = get_skills(candidate)
    if isinstance(skills, list):
        skills_list = [str(item).strip() for item in skills if str(item).strip()]
        if skills_list:
            metadata["skills"] = skills_list
    elif skills:
        skills_text = normalize_text(skills)
        if "," in skills_text:
            metadata["skills"] = [item.strip() for item in skills_text.split(",") if item.strip()]
        else:
            metadata["skills"] = skills_text

    score = candidate.get("Score")
    if isinstance(score, str) and score.strip():
        try:
            score = int(score) if score.strip().isdigit() else float(score)
        except ValueError:
            score = None
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        metadata["score"] = score

    return {key: value for key, value in metadata.items() if value not in ("", None, [])}


def format_pinecone_id(number: int) -> str:
    """Turn a counter into a simple padded id, e.g. 1 -> "0001"."""
    return str(number).zfill(ID_PAD_WIDTH)


def read_id_counter(counter_file: str) -> int:
    """Return the last used id number so ids keep increasing across runs."""
    path = Path(counter_file)
    if not path.exists():
        return 0
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        logger.warning("Could not read id counter file %s, starting from 0", counter_file)
        return 0


def write_id_counter(counter_file: str, value: int) -> None:
    Path(counter_file).write_text(str(value), encoding="utf-8")


def parse_candidates_payload(payload: Any) -> list[dict[str, Any]]:
    """Support common Bubble/custom pagination response shapes."""
    if isinstance(payload, list):
        return payload

    if not isinstance(payload, dict):
        raise ValueError("Candidates API response must be a JSON object or array")

    response = payload.get("response")
    if isinstance(response, dict):
        for key in ("Applications", "results", "candidates", "data"):
            value = response.get(key)
            if isinstance(value, list):
                return value

    for key in ("Applications", "results", "candidates", "data", "items"):
        value = payload.get(key)
        if isinstance(value, list):
            return value

    raise ValueError("Could not find candidate list in API response")


def fetch_candidates(
    settings: Settings,
    start_page: int = 1,
    end_page: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield candidates from start_page to end_page (inclusive). end_page=None means all."""
    session = requests.Session()
    headers = {"Accept": "application/json"}
    if settings.bubble_api_token:
        headers["Authorization"] = f"Bearer {settings.bubble_api_token}"

    page = start_page
    while True:
        params = {"page": page}

        def request_page() -> requests.Response:
            response = session.get(
                settings.candidates_url,
                headers=headers,
                params=params,
                timeout=settings.request_timeout,
            )
            response.raise_for_status()
            return response

        response = retry_call("Fetch candidates page", settings.max_retries, request_page)
        payload = response.json()
        candidates = parse_candidates_payload(payload)
        if not candidates:
            break

        logger.info("Fetched %s candidates on page %s", len(candidates), page)
        yield from candidates

        # Stop on a short page; out-of-range pages can hang on the server.
        if len(candidates) < settings.page_size:
            break
        if end_page is not None and page >= end_page:
            break
        page += 1


def embed_texts(client: OpenAI, texts: list[str], max_retries: int) -> list[list[float]]:
    def request_embeddings() -> Any:
        return client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
            dimensions=EMBEDDING_DIMENSIONS,
        )

    response = retry_call("Create embeddings", max_retries, request_embeddings)
    return [item.embedding for item in response.data]


def chunked(items: Iterable[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for item in items:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def candidate_exists_in_index(pinecone_index: Any, candidate_id: str) -> bool:
    """Return True if a vector with this candidate_id already exists in Pinecone."""
    result = pinecone_index.query(
        vector=[0.0] * EMBEDDING_DIMENSIONS,
        top_k=1,
        include_metadata=False,
        filter={"candidate_id": candidate_id},
    )
    matches = result.get("matches", []) if isinstance(result, dict) else result.matches
    return bool(matches)


def upsert_batch(
    candidates: list[dict[str, Any]],
    openai_client: OpenAI,
    pinecone_index: Any,
    max_retries: int,
    start_number: int,
) -> list[dict[str, str]]:
    """Embed and upsert a batch, returning {pinecone_id, candidate_id} pairs."""
    valid_candidates: list[dict[str, Any]] = []
    texts: list[str] = []
    skipped_drafts = 0
    skipped_existing = 0
    seen_in_batch: set[str] = set()

    for candidate in candidates:
        text = build_embedding_text(candidate)
        if not text:
            # Draft / incomplete application with no skills, title, or summary.
            skipped_drafts += 1
            continue

        try:
            candidate_id = get_candidate_id(candidate)
        except ValueError as exc:
            logger.warning("Skipping candidate with missing id: %s", exc)
            continue

        if candidate_id in seen_in_batch:
            skipped_existing += 1
            continue

        if candidate_exists_in_index(pinecone_index, candidate_id):
            skipped_existing += 1
            seen_in_batch.add(candidate_id)
            continue

        seen_in_batch.add(candidate_id)
        valid_candidates.append(candidate)
        texts.append(text)

    if skipped_drafts:
        logger.info("Skipped %s draft candidates with no embeddable text", skipped_drafts)
    if skipped_existing:
        logger.info("Skipped %s candidates already indexed in Pinecone", skipped_existing)

    if not valid_candidates:
        return []

    embeddings = embed_texts(openai_client, texts, max_retries)

    vectors: list[dict[str, Any]] = []
    report_items: list[dict[str, str]] = []
    for offset, (candidate, embedding) in enumerate(
        zip(valid_candidates, embeddings, strict=True), start=1
    ):
        pinecone_id = format_pinecone_id(start_number + offset)
        candidate_id = get_candidate_id(candidate)
        vectors.append(
            {
                "id": pinecone_id,
                "values": embedding,
                "metadata": build_metadata(candidate),
            }
        )
        report_items.append({"pinecone_id": pinecone_id, "candidate_id": candidate_id})

    retry_call(
        "Upsert Pinecone vectors",
        max_retries,
        lambda: pinecone_index.upsert(vectors=vectors),
    )
    return report_items


def report_to_backend(settings: Settings, report_items: list[dict[str, str]]) -> None:
    """Send the inserted {pinecone_id, candidate_id} pairs back to the backend API."""
    if not settings.backend_report_url or not report_items:
        return

    headers = {"Content-Type": "application/json"}
    if settings.backend_api_token:
        headers["Authorization"] = f"Bearer {settings.backend_api_token}"

    def post_report() -> requests.Response:
        response = requests.post(
            settings.backend_report_url,
            headers=headers,
            json={"records": report_items},
            timeout=60,
        )
        response.raise_for_status()
        return response

    retry_call("Report to backend", settings.max_retries, post_report)
    logger.info("Reported %s records to backend", len(report_items))


def write_failure_log(candidate: dict[str, Any], error: Exception) -> None:
    record = {"candidate": candidate, "error": str(error)}
    with open("failed_candidates.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=True) + "\n")


def run_pipeline(
    settings: Settings,
    dry_run: bool = False,
    start_page: int = 1,
    end_page: int | None = None,
) -> int:
    openai_client = None
    pinecone_index = None
    if not dry_run:
        openai_client = OpenAI()
        pinecone_client = Pinecone(api_key=settings.pinecone_api_key)
        pinecone_index = pinecone_client.Index(settings.pinecone_index_name)

    counter = read_id_counter(settings.id_counter_file)
    total_upserted = 0
    candidates = fetch_candidates(settings, start_page=start_page, end_page=end_page)
    for batch in chunked(candidates, settings.batch_size):
        if dry_run:
            logger.info("Dry run: prepared %s candidates", len(batch))
            continue

        if openai_client is None or pinecone_index is None:
            raise RuntimeError("OpenAI and Pinecone clients were not initialized")

        try:
            report_items = upsert_batch(
                candidates=batch,
                openai_client=openai_client,
                pinecone_index=pinecone_index,
                max_retries=settings.max_retries,
                start_number=counter,
            )
            counter += len(report_items)
            write_id_counter(settings.id_counter_file, counter)
            total_upserted += len(report_items)
            logger.info("Total vectors upserted: %s", total_upserted)
        except Exception as exc:  # noqa: BLE001 - persist failed batch details.
            logger.exception("Batch failed after retries")
            for candidate in batch:
                write_failure_log(candidate, exc)

    return total_upserted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed candidate records and upsert to Pinecone.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and prepare candidates without calling OpenAI or Pinecone.",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="First page to process (50 candidates per page). Default: 1.",
    )
    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        help="Last page to process, inclusive. Default: all pages.",
    )
    args = parser.parse_args()
    if args.start_page < 1:
        parser.error("--start-page must be >= 1")
    if args.end_page is not None and args.end_page < args.start_page:
        parser.error("--end-page must be >= --start-page")
    return args


def main() -> None:
    load_dotenv()
    configure_logging()
    args = parse_args()
    settings = Settings.from_env(dry_run=args.dry_run)
    total = run_pipeline(
        settings,
        dry_run=args.dry_run,
        start_page=args.start_page,
        end_page=args.end_page,
    )
    logger.info("Pipeline finished. Upserted %s vectors.", total)


if __name__ == "__main__":
    main()
