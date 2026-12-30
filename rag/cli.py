"""Command line interface: python -m rag "your question"."""
from __future__ import annotations

import argparse
import json

from .pipeline import RAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Ask questions over a folder of markdown documents, with citations.",
    )
    parser.add_argument("question", nargs="+", help="The question to ask.")
    parser.add_argument("--docs", default="corpus", help="Folder with .md documents (default: corpus).")
    parser.add_argument("--top-k", type=int, default=4, help="Number of passages to retrieve (default: 4).")
    parser.add_argument("--chunk-size", type=int, default=120, help="Words per chunk (default: 120).")
    parser.add_argument("--overlap", type=int, default=30, help="Words shared by adjacent chunks (default: 30).")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipe = RAGPipeline(chunk_size=args.chunk_size, overlap=args.overlap, top_k=args.top_k)
    if pipe.add_directory(args.docs) == 0:
        print(f"No .md documents found in: {args.docs}")
        return 2
    result = pipe.answer(" ".join(args.question))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["answer"])
        if result["sources"]:
            print("\nSources:")
            for source in result["sources"]:
                print(f"  - {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
