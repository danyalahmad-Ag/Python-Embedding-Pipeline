"""Search candidate vectors in Pinecone by metadata, no console needed."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from pinecone import Pinecone

EMBEDDING_DIMENSIONS = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search candidate vectors by metadata.")
    parser.add_argument("--employer-id", help="Filter by employer_id (Related Company).")
    parser.add_argument("--candidate-id", help="Filter by candidate_id (_id).")
    parser.add_argument("--job-uid", help="Filter by job_uid (Related Job).")
    parser.add_argument("--min-score", type=float, help="Only candidates with score >= this.")
    parser.add_argument("--limit", type=int, default=100, help="Max results (default 100).")
    return parser.parse_args()


def build_filter(args: argparse.Namespace) -> dict:
    flt: dict = {}
    if args.employer_id:
        flt["employer_id"] = args.employer_id.strip()
    if args.candidate_id:
        flt["candidate_id"] = args.candidate_id.strip()
    if args.job_uid:
        flt["job_uid"] = args.job_uid.strip()
    if args.min_score is not None:
        flt["score"] = {"$gte": args.min_score}
    return flt


def main() -> None:
    load_dotenv()
    args = parse_args()
    flt = build_filter(args)
    if not flt:
        raise SystemExit("Provide at least one filter, e.g. --employer-id <id>")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(os.environ["PINECONE_INDEX_NAME"])

    result = index.query(
        vector=[0.0] * EMBEDDING_DIMENSIONS,
        top_k=args.limit,
        include_metadata=True,
        filter=flt,
    )
    matches = result.get("matches", []) if isinstance(result, dict) else result.matches

    print(f"Filter: {flt}")
    print(f"Found {len(matches)} record(s)\n")
    header = f"{'pinecone_id':<12} {'score':>6}  {'candidate_id':<34} title"
    print(header)
    print("-" * len(header))
    for match in matches:
        metadata = match["metadata"] if isinstance(match, dict) else match.metadata
        match_id = match["id"] if isinstance(match, dict) else match.id
        print(
            f"{match_id:<12} {str(metadata.get('score','')):>6}  "
            f"{str(metadata.get('candidate_id','')):<34} {metadata.get('title','')}"
        )


if __name__ == "__main__":
    main()
