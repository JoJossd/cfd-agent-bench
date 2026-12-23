#!/usr/bin/env python3
"""Build a lightweight offline SQLite FTS5 (BM25) documentation index for CFD Agent Bench.

Combines:
1. Pinned upstream reference corpus in offline_rag/corpus/ (OpenFOAM v2412 headers, Gmsh texinfo)
2. Local OpenFOAM v2412 etc/ templates & dictionaries (if OpenFOAM is installed)
3. Exact installed Python API docstrings for CadQuery and Gmsh (via AST/inspect)
4. Workspace SKILL.md quick reference (if present)
"""
from __future__ import annotations

import ast
import inspect
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = ROOT / "corpus"
DEFAULT_DB = ROOT / "cfd_docs.db"


def _strip_texinfo(text: str) -> str:
    """Convert Gmsh .texi into clean searchable plain text while preserving tables and code."""
    text = re.sub(r"@c\b.*", "", text)
    text = re.sub(r"@(?:code|var|samp|file|option|command|emph|strong|t|b|i|r|sc)\{([^}]*)\}", r"\1", text)
    text = re.sub(r"@(?:xref|pxref|ref)\{([^}]*)\}", r"see \1", text)
    text = re.sub(r"@(?:end\s+)?(?:example|verbatim|smallexample|itemize|enumerate|table|ftable|vtable|multitable|group|cartouche|display|flushleft)\b.*", "", text)
    text = re.sub(r"@itemx?\s*", "- ", text)
    text = re.sub(r"@tab\b", " | ", text)
    text = re.sub(r"@@", "@", text)
    text = re.sub(r"@\{", "{", text)
    text = re.sub(r"@\}", "}", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(
    text: str,
    max_chars: int = 3200,
    overlap: int = 300,
    heading_re: str | None = None,
) -> list[tuple[str, str]]:
    """Split text into searchable chunks, preferring natural section headings."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    if heading_re:
        matches = list(re.finditer(heading_re, text, flags=re.MULTILINE))
        if len(matches) >= 2:
            if matches[0].start() > 100:
                sections.append(("Overview", text[: matches[0].start()].strip()))
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                sec_title = m.group(0).strip().lstrip("#@").strip()[:100]
                sections.append((sec_title, text[start:end].strip()))
        else:
            sections = [("", text)]
    else:
        sections = [("", text)]

    chunks: list[tuple[str, str]] = []
    for sec_title, sec_body in sections:
        if len(sec_body) <= max_chars:
            chunks.append((sec_title, sec_body))
            continue
        pos = 0
        part = 1
        while pos < len(sec_body):
            end = min(len(sec_body), pos + max_chars)
            if end < len(sec_body):
                nl = sec_body.rfind("\n", pos + max_chars // 2, end)
                if nl > pos:
                    end = nl
            label = f"{sec_title} (part {part})" if sec_title else f"part {part}"
            chunks.append((label, sec_body[pos:end].strip()))
            if end >= len(sec_body):
                break
            pos = max(end - overlap, pos + 1)
            part += 1
    return chunks


def _extract_python_api_docs(module_name: str, lib_name: str, max_files: int = 40) -> list[tuple[str, str, str, str]]:
    """Extract classes, methods, functions, and docstrings directly from an installed Python package."""
    docs: list[tuple[str, str, str, str]] = []
    try:
        mod = __import__(module_name)
    except Exception as exc:
        print(f"[skip] Python module {module_name} not importable: {exc}", file=sys.stderr)
        return docs

    mod_file = Path(inspect.getsourcefile(mod) or mod.__file__)
    if mod_file.name == "__init__.py":
        py_files = sorted(mod_file.parent.rglob("*.py"))[:max_files]
    else:
        py_files = [mod_file]

    for py_path in py_files:
        try:
            src = py_path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
        except Exception:
            continue

        rel = py_path.name if len(py_files) == 1 else str(py_path.relative_to(mod_file.parent))
        # Group functions/classes cleanly by top-level class or module chunk
        top_funcs: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                cls_doc = ast.get_docstring(node) or ""
                lines = [f"class {node.name}:", f"  {cls_doc.strip()}" if cls_doc else ""]
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("_") and item.name != "__init__":
                            continue
                        sig = _format_func_sig(item)
                        fdoc = (ast.get_docstring(item) or "").strip()
                        fdoc_short = "\n    ".join(fdoc.splitlines()[:18]) if fdoc else ""
                        lines.append(f"  def {item.name}{sig}:")
                        if fdoc_short:
                            lines.append(f"    {fdoc_short}")
                body = "\n".join(l for l in lines if l is not None).strip()
                if len(body) > 40:
                    for sub_title, chunk in _chunk_text(body, max_chars=3200, overlap=250):
                        title = f"{module_name}.{node.name}" + (f" - {sub_title}" if sub_title else "")
                        docs.append((lib_name, title, f"{module_name}/{rel}:{node.name}", chunk))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                sig = _format_func_sig(node)
                fdoc = (ast.get_docstring(node) or "").strip()
                fdoc_short = "\n  ".join(fdoc.splitlines()[:16]) if fdoc else ""
                entry = f"def {node.name}{sig}:" + (f"\n  {fdoc_short}" if fdoc_short else "")
                top_funcs.append(entry)

        if top_funcs:
            joined = "\n\n".join(top_funcs)
            for sub_title, chunk in _chunk_text(joined, max_chars=3200, overlap=250):
                title = f"{module_name}/{rel} functions" + (f" - {sub_title}" if sub_title else "")
                docs.append((lib_name, title, f"{module_name}/{rel}", chunk))

    return docs


def _format_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args_str = ast.unparse(node.args)
        ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        return f"({args_str}){ret}"
    except Exception:
        return "(...)"


def _collect_corpus_docs(corpus_dir: Path) -> list[tuple[str, str, str, str]]:
    """Load downloaded OpenFOAM headers and Gmsh texinfo manuals from corpus_dir."""
    docs: list[tuple[str, str, str, str]] = []
    if not corpus_dir.exists():
        return docs

    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(corpus_dir)
        lib = rel.parts[0] if len(rel.parts) > 1 else "general"
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".texi":
            cleaned = _strip_texinfo(raw)
            chunks = _chunk_text(
                cleaned,
                max_chars=3200,
                overlap=300,
                heading_re=r"^@(?:chapter|section|subsection|subsubsection|node)\s+.+$",
            )
            for sub, body in chunks:
                title = f"{path.stem}: {sub}" if sub else path.stem
                docs.append((lib, title, str(rel), body))
        else:
            if path.suffix == ".md":
                heading_re = r"^#{1,3}\s+.+$"
            elif path.name == "gmsh_manual.txt":
                heading_re = r"^\d+(?:\.\d+){0,2}\s+[A-Z].+$"
            else:
                heading_re = None
            chunks = _chunk_text(raw, max_chars=3400, overlap=300, heading_re=heading_re)
            for sub, body in chunks:
                title = f"{path.name} {sub}".strip()
                docs.append((lib, title, str(rel), body))
    return docs


def _collect_openfoam_etc_docs() -> list[tuple[str, str, str, str]]:
    """Index official OpenFOAM v2412 etc/templates and etc/controlDict from container if present."""
    docs: list[tuple[str, str, str, str]] = []
    etc_dir = Path(os.environ.get("FOAM_ETC", "/usr/lib/openfoam/openfoam2412/etc"))
    if not etc_dir.exists():
        return docs

    targets = [etc_dir / "controlDict"]
    tpl_dir = etc_dir / "templates"
    if tpl_dir.exists():
        targets.extend(sorted(p for p in tpl_dir.rglob("*") if p.is_file()))

    for path in targets:
        if not path.exists() or path.stat().st_size > 120_000:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        rel = str(path.relative_to(etc_dir))
        for sub, body in _chunk_text(text, max_chars=3200, overlap=200):
            title = f"OpenFOAM etc/{rel} {sub}".strip()
            docs.append(("openfoam", title, f"etc/{rel}", body))
    return docs


def _collect_skill_docs(skill_path: Path) -> list[tuple[str, str, str, str]]:
    if not skill_path.exists():
        return []
    text = skill_path.read_text(encoding="utf-8", errors="ignore")
    docs = []
    for sub, body in _chunk_text(text, max_chars=3200, overlap=200, heading_re=r"^#{1,3}\s+.+$"):
        title = f"CFD API Quick Reference: {sub}".strip()
        docs.append(("reference", title, "SKILL.md", body))
    return docs


def build_db(db_path: Path, corpus_dir: Path, skill_path: Path | None = None) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    all_docs: list[tuple[str, str, str, str]] = []
    all_docs.extend(_collect_corpus_docs(corpus_dir))
    all_docs.extend(_collect_openfoam_etc_docs())
    if skill_path:
        all_docs.extend(_collect_skill_docs(skill_path))
    all_docs.extend(_extract_python_api_docs("cadquery", "cadquery", max_files=60))
    all_docs.extend(_extract_python_api_docs("gmsh", "gmsh", max_files=5))

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE docs (
            id TEXT PRIMARY KEY,
            lib TEXT NOT NULL,
            title TEXT NOT NULL,
            path TEXT NOT NULL,
            content TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            id UNINDEXED,
            lib,
            title,
            path,
            content,
            tokenize = "unicode61 tokenchars '_-.'"
        );
        """
    )

    counts: dict[str, int] = {}
    for idx, (lib, title, path, content) in enumerate(all_docs, 1):
        doc_id = f"{lib}:{idx:04d}"
        cur.execute(
            "INSERT INTO docs (id, lib, title, path, content) VALUES (?, ?, ?, ?, ?)",
            (doc_id, lib, title, path, content),
        )
        cur.execute(
            "INSERT INTO docs_fts (id, lib, title, path, content) VALUES (?, ?, ?, ?, ?)",
            (doc_id, lib, title, path, content),
        )
        counts[lib] = counts.get(lib, 0) + 1

    cur.execute("INSERT INTO docs_fts(docs_fts) VALUES('optimize')")
    conn.commit()
    conn.close()

    size_kb = db_path.stat().st_size / 1024
    print(f"Built {db_path} ({size_kb:.1f} KB), total chunks={len(all_docs)}, breakdown={counts}")


def main() -> None:
    db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DB
    corpus_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CORPUS
    skill_path = Path(sys.argv[3]) if len(sys.argv) > 3 else (ROOT.parent / "skills" / "cfd-api-reference" / "SKILL.md")
    build_db(db_path, corpus_dir, skill_path)


if __name__ == "__main__":
    main()
