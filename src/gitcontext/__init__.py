import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def index_name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("use 1–64 letters, digits, hyphens, or underscores, starting with a letter or digit")
    return value


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected zero or a positive integer")
    return number


def arguments():
    parser = argparse.ArgumentParser(description="Ask questions about a Git repository.")
    commands = parser.add_subparsers(dest="command", required=True)
    root = commands.add_parser("root", help="print the root of a Git working tree")
    root.add_argument("path", nargs="?", type=Path, default=Path("."))

    storage = argparse.ArgumentParser(add_help=False)
    storage.add_argument("--index", type=index_name, default="default", help="index name (default: default)")
    storage.add_argument("--db", type=Path, default=os.getenv("GITCONTEXT_DB", ".gitcontext/qdrant"),
                         help="local Qdrant storage directory")
    index = commands.add_parser("index", parents=[storage], help="index a local repository or public GitHub URL")
    index.add_argument("repository")
    index.add_argument("--history", type=nonnegative, default=50, help="number of commits to index (default: 50)")

    ask = commands.add_parser("ask", parents=[storage], help="answer one question with citations")
    ask.add_argument("question")
    commands.add_parser("chat", parents=[storage], help="start an interactive chat")
    evaluation = commands.add_parser("evaluate", parents=[storage], help="score a JSONL evaluation dataset")
    evaluation.add_argument("dataset", type=Path)

    args = sys.argv[1:]
    if not args or len(args) == 1 and not args[0].startswith("-") and args[0] not in commands.choices:
        args = ["root", *args]
    return parser, parser.parse_args(args)


def print_answer(answer):
    print(answer.text)
    if answer.sources:
        print()
    for number, chunk in answer.sources.items():
        location = chunk.path
        if chunk.start_line is not None:
            location += f":{chunk.start_line}-{chunk.end_line}"
        print(f"[{number}] {location} @ {chunk.commit}")
        if chunk.url:
            print(f"    {chunk.url}")


def chat(search):
    conversation = []
    try:
        while question := input("gitcontext> ").strip():
            previous = conversation[-1]["question"] if conversation else ""
            _, evidence = search.retrieve(question, history=previous)
            answer = search.answer(question, evidence, conversation=conversation)
            print_answer(answer)
            conversation.append({"question": question, "answer": answer.text})
            conversation = conversation[-3:]
    except (EOFError, KeyboardInterrupt):
        print()


def main() -> None:
    parser, args = arguments()
    try:
        if args.command == "root":
            if not args.path.is_dir():
                parser.error(f"not a directory: {args.path}")
            subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=args.path, check=True)
            return

        from qdrant_client import QdrantClient

        from .evaluation import evaluate
        from .model_api import ModelAPI
        from .search import RepositorySearch, index_repository

        api = ModelAPI()
        client = QdrantClient(path=str(args.db))
        try:
            if args.command == "index":
                result = index_repository(client, api, args.index, args.repository, args.history)
                print(json.dumps(result, indent=2))
                return
            search = RepositorySearch(client, api, args.index)
            if args.command == "ask":
                _, evidence = search.retrieve(args.question)
                print_answer(search.answer(args.question, evidence))
            elif args.command == "chat":
                chat(search)
            else:
                print(json.dumps(evaluate(search, args.dataset), indent=2, ensure_ascii=False))
        finally:
            client.close()
    except subprocess.CalledProcessError:
        parser.exit(1)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"gitcontext: {error}\n")
