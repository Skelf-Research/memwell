"""Command line entry point for serving Memwell and backing up collections."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import TYPE_CHECKING, Any, BinaryIO

from memwell import __version__

if TYPE_CHECKING:
    from memwell.store import Collection


def _export_collection(collection: Collection) -> None:
    page_size = 1000
    offset = 0
    while True:
        rows, _ = collection.list(limit=page_size, offset=offset)
        for row in rows:
            print(
                json.dumps(
                    {"text": row.text, "metadata": row.metadata, "document_id": row.document_id}
                )
            )
        if len(rows) < page_size:
            break
        offset += len(rows)


def _read_backup(source: BinaryIO) -> list[dict[str, Any]]:
    items = []
    for number, line in enumerate(source, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Line {number}: invalid JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {number}: expected a JSON object")
        text = item.get("text")
        metadata = item.get("metadata", {})
        document_id = item.get("document_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {number}: expected non-empty text")
        if not isinstance(metadata, dict):
            raise ValueError(f"Line {number}: expected metadata to be a JSON object")
        if "document_id" in metadata:
            raise ValueError(
                f"Line {number}: 'document_id' is reserved in metadata; "
                "pass it as the item's document_id field"
            )
        if document_id is not None and not isinstance(document_id, str):
            raise ValueError(f"Line {number}: expected document_id to be a string or null")
        items.append({"text": text, "metadata": metadata, "document_id": document_id})
    return items


def _run_backup(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from memwell.config import Settings
    from memwell.embeddings import make_embedder
    from memwell.store import MemwellError, Store

    try:
        items = _read_backup(sys.stdin.buffer) if args.command == "import" else None
        settings = Settings.from_env()
        store = Store(args.data_dir or settings.data_dir, make_embedder(settings))
        try:
            if items is None:
                _export_collection(store.get(args.collection))
            else:
                store.get_or_create(args.collection).add(items, chunk=False)
        finally:
            store.close()
    except (MemwellError, OSError, ValueError) as exc:
        parser.exit(1, f"memwell: {exc}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="memwell", description="Self-hosted agent memory server")
    parser.add_argument("--version", action="version", version=f"memwell {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--host", help="bind address (default: MEMWELL_HOST or 127.0.0.1)")
    serve.add_argument("--port", type=int, help="port (default: MEMWELL_PORT or 8000)")
    serve.add_argument(
        "--data-dir", help="where data is stored (default: MEMWELL_DATA_DIR or ./data)"
    )

    mcp_cmd = sub.add_parser("mcp", help="run the MCP server over stdio")
    mcp_cmd.add_argument(
        "--url",
        help="connect to a running memwell server instead of opening local data (default: MEMWELL_URL)",
    )
    mcp_cmd.add_argument(
        "--collection",
        default="default",
        help="default collection for remember and recall (default: default)",
    )
    mcp_cmd.add_argument(
        "--data-dir",
        help="where data is stored in local mode (default: MEMWELL_DATA_DIR or ./data)",
    )

    for command, help_text in (
        ("export", "write a local collection as JSON Lines to stdout"),
        ("import", "read a JSON Lines backup from stdin into a local collection"),
    ):
        backup = sub.add_parser(command, help=help_text)
        backup.add_argument("collection", help="collection name")
        backup.add_argument(
            "--data-dir", help="where data is stored (default: MEMWELL_DATA_DIR or ./data)"
        )

    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from memwell.config import Settings
        from memwell.server import create_app

        if args.data_dir:
            os.environ["MEMWELL_DATA_DIR"] = args.data_dir
        try:
            settings = Settings.from_env()
        except ValueError as exc:
            parser.error(str(exc))
        uvicorn.run(
            create_app(settings),
            host=args.host or settings.host,
            port=args.port or settings.port,
        )
    elif args.command == "mcp":
        if args.url and args.data_dir:
            parser.error("Cannot combine --url with --data-dir")
        # Never let logs write to stdout when serving MCP over stdio.
        logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
        from memwell.config import Settings

        try:
            settings = Settings.from_env()
        except ValueError as exc:
            parser.error(str(exc))
        try:
            from memwell.mcp import create_mcp_server
        except ImportError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc

        if args.data_dir:
            settings.data_dir = args.data_dir
        url = args.url or (None if args.data_dir else (os.environ.get("MEMWELL_URL") or None))
        try:
            server = create_mcp_server(
                url=url,
                api_key=settings.api_key,
                settings=settings,
                default_collection=args.collection,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2) from exc
        server.run(transport="stdio")
    elif args.command in {"export", "import"}:
        _run_backup(args, parser)


if __name__ == "__main__":
    main()
