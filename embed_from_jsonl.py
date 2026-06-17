"""Embed candidates from a local JSONL file and upsert to Pinecone.

Each line in the input file must be one JSON object (Bubble application record).
Uses the same labeled embedding text, metadata, sequential ids, and index as
candidate_embedding_pipeline.py — but reads from disk instead of the API.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

from candidate_embedding_pipeline import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_ID_COUNTER_FILE,
    DEFAULT_MAX_RETRIES,
    build_embedding_text,
    chunked,
    configure_logging,
    get_candidate_id,
    read_id_counter,
    report_to_backend,
    upsert_batch,
    write_failure_log,
    write_id_counter,
)

logger = logging.getLogger("embed_from_jsonl")


@dataclass(frozen=True)
class JsonSettings:
    pinecone_api_key: str
    pinecone_index_name: str
    backend_report_url: str | None = None
    backend_api_token: str | None = None
    id_counter_file: str = DEFAULT_ID_COUNTER_FILE
    batch_size: int = DEFAULT_BATCH_SIZE
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def from_env(cls, dry_run: bool = False) -> "JsonSettings":
        if not dry_run:
            required = {
                "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
                "PINECONE_API_KEY": os.getenv("PINECONE_API_KEY"),
                "PINECONE_INDEX_NAME": os.getenv("PINECONE_INDEX_NAME"),
            }
            missing = [key for key, value in required.items() if not value]
            if missing:
                raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

        return cls(
            pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
            pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", ""),
            backend_report_url=os.getenv("BACKEND_REPORT_URL"),
            backend_api_token=os.getenv("BACKEND_API_TOKEN"),
            id_counter_file=os.getenv("ID_COUNTER_FILE", DEFAULT_ID_COUNTER_FILE),
            batch_size=int(os.getenv("UPSERT_BATCH_SIZE", DEFAULT_BATCH_SIZE)),
            max_retries=int(os.getenv("MAX_RETRIES", DEFAULT_MAX_RETRIES)),
        )


def load_candidates_from_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load one JSON object per line. Blank lines are ignored."""
    candidates: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} in {path} must be a JSON object")
            candidates.append(record)
    return candidates


def iter_candidates(path: Path) -> Iterator[dict[str, Any]]:
    candidates = load_candidates_from_jsonl(path)
    logger.info("Loaded %s candidates from %s", len(candidates), path)
    yield from candidates


def run_json_pipeline(settings: JsonSettings, input_path: Path, dry_run: bool = False) -> int:
    openai_client = None
    pinecone_index = None
    if not dry_run:
        openai_client = OpenAI()
        pinecone_client = Pinecone(api_key=settings.pinecone_api_key)
        pinecone_index = pinecone_client.Index(settings.pinecone_index_name)

    counter = read_id_counter(settings.id_counter_file)
    total_upserted = 0
    for batch in chunked(iter_candidates(input_path), settings.batch_size):
        if dry_run:
            embeddable = sum(1 for c in batch if build_embedding_text(c))
            logger.info(
                "Dry run: batch %s records, %s embeddable, %s drafts",
                len(batch),
                embeddable,
                len(batch) - embeddable,
            )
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
            report_to_backend(settings, report_items)
        except Exception as exc:  # noqa: BLE001 - persist failed batch details.
            logger.exception("Batch failed after retries")
            for candidate in batch:
                write_failure_log(candidate, exc)

    return total_upserted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed candidates from a JSONL file and upsert to Pinecone.",
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to JSONL file (one candidate JSON object per line).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and validate records without calling OpenAI or Pinecone.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    configure_logging()
    args = parse_args()
    if not args.input_file.exists():
        raise SystemExit(f"Input file not found: {args.input_file}")

    settings = JsonSettings.from_env(dry_run=args.dry_run)
    total = run_json_pipeline(settings, args.input_file, dry_run=args.dry_run)
    logger.info("Finished. Upserted %s vectors.", total)


if __name__ == "__main__":
    main()
