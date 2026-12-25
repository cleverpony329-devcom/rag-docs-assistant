"""Command line: rag-docs index | search | ask | answers | eval | serve."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import anthropic

from .answer import MODEL, Answerer, AnswerError
from .chunks import load_docs
from .evaluate import evaluate, load_items
from .search import Index, LocalEmbedder

BASE_URL = "https://fastapi.tiangolo.com"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-docs", description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("index"), help="index folder")
    parser.add_argument("--base-url", default=BASE_URL, help="site that source links point to")
    parser.add_argument("--model", default=MODEL, help="Claude model for answers")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="build the index from a folder of Markdown")
    index.add_argument("docs", type=Path)
    index.add_argument("--exclude", action="append", default=[], help="glob to skip; repeatable")
    index.add_argument("--include-root", type=Path, help="folder that code includes may read from")

    for name, text in (("search", "show matching passages"), ("ask", "answer with citations")):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
        command.add_argument("-k", type=int, default=6, choices=range(1, 21), metavar="1-20")

    answers = commands.add_parser("answers", help="answer a question file, one API call each")
    answers.add_argument("questions", type=Path)
    answers.add_argument("output", type=Path)

    commands.add_parser("eval", help="measure search quality").add_argument("questions", type=Path)

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def run(args: argparse.Namespace) -> None:
    if args.command == "index":
        if not args.docs.is_dir():
            raise ValueError(f"not a folder: {args.docs}")
        chunks = load_docs(args.docs, tuple(args.exclude), args.include_root)
        Index.build(chunks, LocalEmbedder()).save(args.index)
        pages = len({chunk.page for chunk in chunks})
        print(f"Indexed {len(chunks)} passages from {pages} pages in {args.index}")
        return

    if not (args.index / "chunks.json").is_file():
        raise ValueError(f"no index in {args.index}; run 'rag-docs index' first")
    index = Index.load(args.index, LocalEmbedder())

    if args.command == "search":
        for chunk in index.search(args.question, args.k):
            print(f"{chunk.heading}\n{chunk.url(args.base_url)}\n")
    elif args.command == "ask":
        answerer = Answerer(args.base_url, model=args.model)
        answer = answerer.answer(args.question, index.search(args.question, args.k))
        print(answer.text)
        for source in answer.sources:
            print(f"\n[{source.number}] {source.title}\n    {source.url}")
    elif args.command == "answers":
        answerer = Answerer(args.base_url, model=args.model)
        with args.output.open("w", encoding="utf-8") as file:
            for item in load_items(args.questions):
                answer = answerer.answer(item.input, index.search(item.input))
                file.write(json.dumps({"id": item.id, "output": answer.text}) + "\n")
                file.flush()
    elif args.command == "eval":
        print("| Search | Hit@1 | Hit@5 | MRR@10 | Missed in top 5 |\n|---|---:|---:|---:|---|")
        for s in evaluate(index, load_items(args.questions)):
            missed = ", ".join(s.missed) or "none"
            print(f"| {s.mode} | {s.hit_1:.2f} | {s.hit_5:.2f} | {s.mrr_10:.2f} | {missed} |")
    elif args.command == "serve":
        import uvicorn

        from .api import create_app

        app = create_app(index, Answerer(args.base_url, model=args.model), args.base_url)
        uvicorn.run(app, host=args.host, port=args.port)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, AnswerError, anthropic.AnthropicError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
