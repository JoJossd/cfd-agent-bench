#!/opt/venv/bin/python
"""Offline lightweight RAG for CFD Agent Bench (SQLite FTS5 + BM25).

Supports two modes over the exact same SQLite FTS5 index:
  1. CLI mode:
       cfd-docs search "forceCoeffs dragDir" --lib openfoam --top-k 5
       cfd-docs read openfoam:0003 --offset 0 --limit 4000
       cfd-docs list --lib gmsh
  2. MCP stdio server mode:
       cfd-docs --mcp
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import logging
import os
import re
import signal
import sqlite3
import sys
from pathlib import Path

DEFAULT_DB = Path(os.environ.get("CFD_DOCS_DB", "/opt/docs/cfd_docs.db"))
if not DEFAULT_DB.exists():
    _local = Path(__file__).resolve().parent / "cfd_docs.db"
    if _local.exists():
        DEFAULT_DB = _local


def _connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Offline docs DB not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _tokenize_query(raw: str) -> list[str]:
    """Extract clean FTS5-safe tokens while keeping identifiers like Edge.makeSpline or kOmegaSST."""
    # Split on whitespace and punctuation except _ - .
    tokens = re.findall(r"[A-Za-z0-9_.-]+", raw)
    # Remove leading/trailing dots/hyphens and bare FTS operators
    cleaned: list[str] = []
    for t in tokens:
        t = t.strip(".-")
        if not t or t.upper() in {"AND", "OR", "NOT", "NEAR"}:
            continue
        cleaned.append(t)
    return cleaned


def _fts_expr(tokens: list[str], op: str = "AND") -> str:
    quoted = [f'"{t.replace(chr(34), "")}"' for t in tokens]
    return f" {op} ".join(quoted)


def search_docs_impl(query: str, lib: str = "", top_k: int = 5, db_path: Path = DEFAULT_DB) -> str:
    tokens = _tokenize_query(query)
    if not tokens:
        return "Empty query. Provide keywords such as 'forceCoeffs dragDir' or 'MSH 2.2 hexahedron'."

    top_k = max(1, min(int(top_k), 15))
    lib = (lib or "").strip().lower()

    def _run_match(expr: str) -> list[sqlite3.Row]:
        sql = (
            "SELECT id, lib, title, path, "
            "snippet(docs_fts, 4, '[', ']', ' ... ', 36) AS snip, "
            "bm25(docs_fts, 0.0, 0.5, 4.0, 2.0, 1.0) AS score "
            "FROM docs_fts WHERE docs_fts MATCH ? "
            + ("AND lib = ? " if lib else "")
            + "ORDER BY score LIMIT ?"
        )
        params = (expr, lib, top_k) if lib else (expr, top_k)
        with contextlib.closing(_connect(db_path)) as conn:
            try:
                return conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []

    # 1) Strict AND match first; 2) fallback to prefix AND; 3) fallback to OR
    rows = _run_match(_fts_expr(tokens, "AND"))
    mode = "AND"
    if not rows and len(tokens) > 1:
        rows = _run_match(_fts_expr(tokens, "OR"))
        mode = "OR"
    if not rows:
        prefix_expr = " OR ".join(f'"{t}"*' for t in tokens if len(t) >= 3)
        if prefix_expr:
            rows = _run_match(prefix_expr)
            mode = "PREFIX"

    if not rows:
        return (
            f"No matches for '{query}'"
            + (f" in lib='{lib}'" if lib else "")
            + ". Try list_docs to inspect available libraries (openfoam, gmsh, cadquery, reference)."
        )

    out = [f"Found {len(rows)} matches (mode={mode}, db={db_path.name}):"]
    for r in rows:
        snip = " ".join(r["snip"].split())
        out.append(f"- [{r['id']}] ({r['lib']}) {r['title']} | {r['path']}\n  {snip}")
    out.append("\nTip: call read_doc(doc_id) to read the full section.")
    return "\n".join(out)


def read_doc_impl(doc_id: str, offset: int = 0, limit: int = 4000, db_path: Path = DEFAULT_DB) -> str:
    offset = max(0, int(offset))
    limit = max(100, min(int(limit), 12000))
    with contextlib.closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT id, lib, title, path, content FROM docs WHERE id = ?",
            (doc_id.strip(),),
        ).fetchone()
    if not row:
        return f"Document ID not found: {doc_id}"
    content = row["content"]
    sliced = content[offset : offset + limit]
    more = f" (more available: offset={offset + len(sliced)})" if offset + len(sliced) < len(content) else ""
    return (
        f"# [{row['id']}] ({row['lib']}) {row['title']}\n"
        f"Source: {row['path']} | chars {offset}..{offset + len(sliced)}/{len(content)}{more}\n\n"
        f"{sliced}"
    )


def list_docs_impl(lib: str = "", limit: int = 40, db_path: Path = DEFAULT_DB) -> str:
    lib = (lib or "").strip().lower()
    with contextlib.closing(_connect(db_path)) as conn:
        summary = conn.execute(
            "SELECT lib, COUNT(*) AS n FROM docs GROUP BY lib ORDER BY lib"
        ).fetchall()
        if lib:
            rows = conn.execute(
                "SELECT id, title, path FROM docs WHERE lib = ? ORDER BY id LIMIT ?",
                (lib, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, lib, title, path FROM docs ORDER BY id LIMIT ?",
                (limit,),
            ).fetchall()
    lines = ["Libraries: " + ", ".join(f"{r['lib']}({r['n']})" for r in summary)]
    for r in rows:
        prefix = f"({r['lib']}) " if "lib" in r.keys() else ""
        lines.append(f"- [{r['id']}] {prefix}{r['title']} ({r['path']})")
    return "\n".join(lines)


def _setup_mcp_logger() -> logging.Logger:
    """Configure file-only lifecycle logging so stdio JSON-RPC stays clean."""
    logger = logging.getLogger("cfd_docs.mcp")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    candidates = [
        Path(os.environ["CFD_DOCS_MCP_LOG"])
        if os.environ.get("CFD_DOCS_MCP_LOG")
        else None,
        Path("/logs/agent/cfd_docs_mcp.log"),
        Path("/tmp/cfd_docs_mcp.log"),
    ]
    for path in candidates:
        if path is None:
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(path, encoding="utf-8")
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s [pid=%(process)d] %(message)s")
            )
            logger.addHandler(handler)
            return logger
        except OSError:
            continue

    logger.addHandler(logging.NullHandler())
    return logger


def run_mcp_server(db_path: Path) -> None:
    logger = _setup_mcp_logger()
    logger.info(
        "Starting cfd_docs MCP server (ppid=%d, pgid=%d, db=%s)",
        os.getppid(),
        os.getpgrp(),
        db_path,
    )
    atexit.register(lambda: logger.info("cfd_docs MCP server exiting"))

    def _on_signal(signum: int, _frame: object) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = str(signum)
        logger.warning("Received signal %s (%d); shutting down", sig_name, signum)
        raise SystemExit(128 + signum)

    for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(_sig, _on_signal)
        except (OSError, ValueError):
            pass

    try:
        from mcp.server.mcpserver import MCPServer as _Server
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _Server  # type: ignore

    mcp = _Server(
        "cfd-docs",
        instructions=(
            "Offline BM25 documentation index for exact container versions of OpenFOAM v2412 (ESI), "
            "Gmsh 4.15 (MSH 2.2/4.1 formats, BoundaryLayer, OCC API), and CadQuery 2.8. "
            "Prefer search_docs -> read_doc before guessing dictionary keys, MSH element numbers, or API signatures."
        ),
    )

    @mcp.tool()
    def search_docs(query: str, lib: str = "", top_k: int = 5) -> str:
        """Full-text BM25 search across offline CFD documentation (lib: openfoam|gmsh|cadquery|reference|'')."""
        try:
            return search_docs_impl(query=query, lib=lib, top_k=top_k, db_path=db_path)
        except Exception as exc:
            logger.exception("search_docs failed (query=%r, lib=%r)", query, lib)
            return (
                f"ERROR: search_docs failed ({type(exc).__name__}: {exc}). "
                "CLI fallback: /opt/venv/bin/python /opt/docs/cfd_docs.py search <query>"
            )

    @mcp.tool()
    def read_doc(doc_id: str, offset: int = 0, limit: int = 4000) -> str:
        """Read a full indexed documentation chunk by doc_id returned from search_docs."""
        try:
            return read_doc_impl(doc_id=doc_id, offset=offset, limit=limit, db_path=db_path)
        except Exception as exc:
            logger.exception("read_doc failed (doc_id=%r)", doc_id)
            return (
                f"ERROR: read_doc failed ({type(exc).__name__}: {exc}). "
                "CLI fallback: /opt/venv/bin/python /opt/docs/cfd_docs.py read <doc_id>"
            )

    @mcp.tool()
    def list_docs(lib: str = "", limit: int = 40) -> str:
        """List available libraries and document IDs in the offline CFD docs index."""
        try:
            return list_docs_impl(lib=lib, limit=limit, db_path=db_path)
        except Exception as exc:
            logger.exception("list_docs failed (lib=%r)", lib)
            return (
                f"ERROR: list_docs failed ({type(exc).__name__}: {exc}). "
                "CLI fallback: /opt/venv/bin/python /opt/docs/cfd_docs.py list"
            )

    try:
        mcp.run(transport="stdio")
    except SystemExit:
        raise
    except Exception:
        logger.exception("cfd_docs MCP transport terminated unexpectedly")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline lightweight CFD RAG (CLI & MCP stdio server)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to SQLite FTS5 database")
    parser.add_argument("--mcp", action="store_true", help="Run as stdio MCP server")
    sub = parser.add_subparsers(dest="cmd")

    p_s = sub.add_parser("search", help="BM25 full-text search")
    p_s.add_argument("query", help="Search keywords")
    p_s.add_argument("--lib", default="", help="Filter by library (openfoam|gmsh|cadquery|reference)")
    p_s.add_argument("--top-k", type=int, default=5)

    p_r = sub.add_parser("read", help="Read document chunk by ID")
    p_r.add_argument("doc_id")
    p_r.add_argument("--offset", type=int, default=0)
    p_r.add_argument("--limit", type=int, default=4000)

    p_l = sub.add_parser("list", help="List indexed libraries/documents")
    p_l.add_argument("--lib", default="")
    p_l.add_argument("--limit", type=int, default=40)

    args = parser.parse_args()
    if args.mcp:
        run_mcp_server(args.db)
        return
    if args.cmd == "search":
        print(search_docs_impl(args.query, lib=args.lib, top_k=args.top_k, db_path=args.db))
    elif args.cmd == "read":
        print(read_doc_impl(args.doc_id, offset=args.offset, limit=args.limit, db_path=args.db))
    elif args.cmd == "list":
        print(list_docs_impl(lib=args.lib, limit=args.limit, db_path=args.db))
    else:
        parser.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
