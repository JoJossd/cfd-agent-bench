#!/usr/bin/env python3
"""Post-run pitfall distiller for Harbor CFD agent runs.

Reads completed Harbor trial logs (`agent/codex.txt` + `result.json`), gates on
verifier reward, extracts failure -> fix episodes, distills task-agnostic
toolchain pitfalls via an OpenAI-compatible LLM endpoint, deduplicates against
existing skill docs, and previews or applies updates to
`skills/cfd-api-reference/references/pitfalls.md`.

Uses Python 3.12 standard library only (zero external dependencies).
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import ipaddress
import json
import os
import re
import sys
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

START_MARKER = "<!-- PITFALL_ENTRIES_START -->"
END_MARKER = "<!-- PITFALL_ENTRIES_END -->"

ERROR_OUTPUT_RE = re.compile(
    r"FOAM FATAL|Traceback \(most recent call last\)|"
    r"\b(?:Exception|AttributeError|TypeError|ValueError|RuntimeError|KeyError|IndexError):|"
    r"Found \d+ undefined faces|Failed \d+ mesh checks|"
    r"floating point exception|SIGSEGV|SIGTERM|ERROR codex_core",
    re.IGNORECASE,
)

# Read-only doc/code inspection commands whose stdout may contain error keywords verbatim
# (e.g., `cat pitfalls.md`, `grep FOAM FATAL script.py`) and should not be misclassified as errors
# when exit_code == 0.
INSPECT_ONLY_CMD_RE = re.compile(
    r"""^\s*(?:/bin/bash\s+-lc\s+['"]?)?(?:cd\s+\S+\s*&&\s*)?(?:cat|head|tail|sed\s+-n|grep|rg|ls|find|wc)\b"""
)

# High-signal CFD toolchain keywords used to prioritize toolchain failures over generic
# Python/shell typos when a long trial exceeds --max-trace-chars.
TOOLCHAIN_RE = re.compile(
    r"FOAM FATAL|openfoam|simpleFoam|pimpleFoam|potentialFoam|gmshToFoam|checkMesh|"
    r"decomposePar|reconstructPar|foamToVTK|postProcess|wallShearStress|forceCoeffs|"
    r"mpirun|MPI_ABORT|\bgmsh\b|BoundaryLayer|Extrude|PhysicalGroup|"
    r"cadquery|\bcq\.|importStep|makeSpline|makeCircle|Workplane|"
    r"polyMesh|controlDict|fvSchemes|fvSolution|turbulenceProperties|decomposeParDict|"
    r"mesh checks|undefined faces|non-orthogonal|skewness|numpy.*trapz",
    re.IGNORECASE,
)

ENTRY_HEADER_RE = re.compile(r"^### \[([a-z0-9][a-z0-9-]*)\]\s+(.+)$")

SYSTEM_PROMPT = """You are a strict Senior Principal CFD Toolchain Curator.
Your job is to distill ONLY genuinely reusable, task-agnostic toolchain pitfalls
from an agent execution trace into a shared skill reference (`pitfalls.md`).

Strict Acceptance Criteria (reject anything failing ANY criterion):
1. REAL & VERIFIED: Both the failure (error/symptom) and the fix must appear in
   the trace evidence. Never invent fixes or record unverified hypotheses.
2. TOOLCHAIN-GENERAL: The pitfall must stem from CadQuery 2.8, Gmsh 4.15,
   OpenFOAM v2412, MPI/parallel execution, or Linux/container tooling.
   REJECT task-specific physics parameters (specific airfoil codes, chord, Re,
   alpha, target Cl/Cd/L/D, mesh cell counts, or magic numbers) and simple
   coding typos.
3. NON-DUPLICATIVE: Do NOT emit anything already covered in the provided
   `SKILL.md` or existing `pitfalls.md` entries.
4. CONCISE & ACTIONABLE: Each field must be 1-2 crisp sentences.

Output Format:
Return ONLY a valid JSON array (no markdown fences, no prose). If no new
generalizable pitfall qualifies, return `[]`.
Each object MUST have exact keys:
- "id": short kebab-case slug (3-6 words, e.g. "openfoam-freestream-missing-value")
- "title": concise title (<= 90 chars)
- "tool": tool name and version (e.g. "OpenFOAM v2412", "Gmsh 4.15", "CadQuery 2.8")
- "symptom": concrete error message or observable failure mode
- "root_cause": verified toolchain/API cause
- "fix": generalizable fix applicable to any future task
- "evidence": trace line IDs (e.g. "L107->L125") showing failure and resolution
"""


@dataclass
class PitfallEntry:
    slug: str
    title: str
    tool: str
    symptom: str
    root_cause: str
    fix: str
    evidence: str = ""

    def render_markdown(self) -> str:
        return (
            f"### [{self.slug}] {self.title}\n"
            f"- **Tool**: {self.tool}\n"
            f"- **Symptom**: {self.symptom}\n"
            f"- **Root Cause**: {self.root_cause}\n"
            f"- **Fix**: {self.fix}"
        )


@dataclass
class TrialInfo:
    trial_dir: Path
    trial_name: str
    task_name: str
    reward: float | None
    exception_type: str | None
    codex_log: Path


def discover_trials(target: Path) -> list[TrialInfo]:
    """Accept either a single trial dir or a job dir containing multiple trials."""
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    candidate_dirs: list[Path] = []
    if (target / "agent" / "codex.txt").is_file():
        candidate_dirs.append(target)
    else:
        for child in sorted(target.iterdir()):
            if child.is_dir() and (child / "agent" / "codex.txt").is_file():
                candidate_dirs.append(child)

    trials: list[TrialInfo] = []
    for tdir in candidate_dirs:
        result_path = tdir / "result.json"
        reward: float | None = None
        exception_type: str | None = None
        task_name = tdir.name.split("__")[0]
        if result_path.is_file():
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
                task_name = data.get("task_name") or task_name
                vr = data.get("verifier_result") or {}
                rewards = vr.get("rewards") or {}
                if "reward" in rewards and rewards["reward"] is not None:
                    reward = float(rewards["reward"])
                exc = data.get("exception_info")
                if isinstance(exc, dict):
                    exception_type = exc.get("exception_type")
            except (json.JSONDecodeError, OSError, ValueError):
                pass
        trials.append(
            TrialInfo(
                trial_dir=tdir,
                trial_name=tdir.name,
                task_name=task_name,
                reward=reward,
                exception_type=exception_type,
                codex_log=tdir / "agent" / "codex.txt",
            )
        )
    return trials


def _compact_output(text: str, max_chars: int = 450) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    # Keep lines matching error patterns plus the tail lines
    err_lines = [ln for ln in lines if ERROR_OUTPUT_RE.search(ln)]
    tail_lines = lines[-8:]
    selected = []
    seen: set[str] = set()
    for ln in err_lines[:6] + tail_lines:
        if ln not in seen:
            selected.append(ln)
            seen.add(ln)
    joined = "\n".join(selected)
    if len(joined) > max_chars:
        joined = "...\n" + joined[-max_chars:]
    return joined


_ERR_STOPWORDS = frozenset(
    {
        "error", "errors", "fatal", "foam", "warning", "traceback", "most", "recent",
        "call", "last", "file", "line", "none", "true", "false", "object", "attribute",
        "module", "type", "unknown", "valid", "from", "import", "return", "print",
        "with", "open", "read", "write", "path", "info", "command", "failed", "exit",
        "code", "python", "bash", "work", "case", "runs", "logs", "stdout", "stderr",
    }
)
_INLINE_PATCH_RE = re.compile(r"\.replace\(|re\.sub\(|sed\s+-i|write_text\(|<<['\"]?PY|apply_patch")
_WHOLE_FILE_CAT_RE = re.compile(r"\bcat\s*>\s*\S+\s*<<")


def _extract_error_keywords(text: str) -> set[str]:
    kws: set[str] = set()
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", text):
        if tok.lower() not in _ERR_STOPWORDS:
            kws.add(tok)
    return kws


def _extract_relevant_lines(raw_cmd: str, keywords: set[str], budget: int, include_patch_lines: bool) -> str:
    lines = raw_cmd.splitlines()
    if len(raw_cmd) <= budget:
        return raw_cmd
    keep: set[int] = set(range(min(3, len(lines))))
    for i, ln in enumerate(lines):
        hit = any(kw in ln for kw in keywords)
        if not hit and include_patch_lines:
            hit = bool(re.search(r"\.replace\(|re\.sub\(|sed\s+-i|write_text\(", ln))
        if hit:
            for j in range(max(0, i - 3), min(len(lines), i + 4)):
                keep.add(j)
    out_parts: list[str] = []
    prev = -1
    for i in sorted(keep):
        if prev != -1 and i > prev + 1:
            out_parts.append("  ...")
        out_parts.append(lines[i])
        prev = i
    if prev < len(lines) - 1:
        out_parts.append("  ...")
    joined = "\n".join(out_parts)
    if len(joined) > budget:
        joined = joined[: budget - 20] + "\n  ... [truncated]"
    return joined


def _compact_cmd(raw_cmd: str, is_recovery: bool = False, err_keywords: set[str] | None = None) -> str:
    cmd = raw_cmd.strip()
    kws = err_keywords or set()
    if _WHOLE_FILE_CAT_RE.search(cmd):
        budget = 1500
        return _extract_relevant_lines(cmd, kws, budget, include_patch_lines=False)
    if _INLINE_PATCH_RE.search(cmd):
        budget = 2500 if is_recovery else 1000
        return _extract_relevant_lines(cmd, kws, budget, include_patch_lines=True)
    budget = 600
    if len(cmd) <= budget:
        return cmd.replace("\n", " ")
    return cmd[: budget - 16].replace("\n", " ") + " ... [truncated]"


def extract_failure_recovery_digest(codex_log: Path, max_chars: int = 60000) -> str:
    """Extract high-signal failure/diagnosis/fix episodes from codex.txt JSONL."""
    raw_lines = codex_log.read_text(encoding="utf-8", errors="replace").splitlines()
    events: list[dict[str, Any]] = []

    for idx, line in enumerate(raw_lines):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if ERROR_OUTPUT_RE.search(line):
                events.append({"line": idx, "kind": "router_error", "text": line[:350]})
            continue

        if obj.get("type") != "item.completed":
            continue
        item = obj.get("item") or {}
        itype = item.get("type")
        if itype == "agent_message":
            txt = (item.get("text") or "").strip()
            if txt:
                events.append({"line": idx, "kind": "agent_message", "text": txt[:600]})
        elif itype == "file_change":
            changes = item.get("changes") or []
            desc = ", ".join(
                f"{c.get('kind', 'edit')} {c.get('path', '')}".strip()
                for c in changes
                if isinstance(c, dict)
            )
            if desc:
                events.append({"line": idx, "kind": "file_change", "text": desc[:400]})
        elif itype == "command_execution":
            cmd = (item.get("command") or "").strip()
            ec = item.get("exit_code")
            out = item.get("aggregated_output") or ""
            is_inspect_ok = (ec == 0) and bool(INSPECT_ONLY_CMD_RE.match(cmd))
            # Allow log tailing/inspection that surfaces real FOAM FATAL / mesh check failures,
            # while ignoring `cat`/`grep` of markdown docs or Python source files.
            if is_inspect_ok and not re.search(
                r"FOAM FATAL|Failed \d+ mesh checks|Found \d+ undefined faces", out
            ):
                is_err = False
            elif is_inspect_ok and re.search(r"SKILL\.md|pitfalls\.md|\.py\b", cmd):
                is_err = False
            else:
                is_err = (ec is not None and ec != 0) or bool(ERROR_OUTPUT_RE.search(out))
            events.append(
                {
                    "line": idx,
                    "kind": "command",
                    "exit_code": ec,
                    "is_err": is_err,
                    "raw_cmd": cmd,
                    "out": _compact_output(out, 420) if is_err else _compact_output(out, 160),
                }
            )
        elif itype == "error":
            events.append({"line": idx, "kind": "codex_error", "text": str(item.get("message", ""))[:300]})

    # Group kept events into episodes with priority:
    #   priority 0 = CFD toolchain failure/recovery episodes (always kept first across full log)
    #   priority 1 = generic shell/Python/router errors (fill remaining char budget)
    priority_map: dict[int, int] = {}
    recovery_keywords: dict[int, set[str]] = {}
    seen_err_sigs: dict[str, int] = {}

    def _mark(index: int, prio: int) -> None:
        if index not in priority_map or prio < priority_map[index]:
            priority_map[index] = prio

    for pos, ev in enumerate(events):
        if ev["kind"] in ("router_error", "codex_error"):
            sig = re.sub(r"\d+", "#", ev["text"][:100])
            if seen_err_sigs.get(sig, 0) < 2:
                seen_err_sigs[sig] = seen_err_sigs.get(sig, 0) + 1
                _mark(pos, 1)
        elif ev["kind"] == "command" and ev["is_err"]:
            # Deduplicate repetitive identical failure loops (keep up to 2 occurrences per signature)
            m = ERROR_OUTPUT_RE.search(ev["out"])
            err_line = ""
            if m:
                line_start = ev["out"].rfind("\n", 0, m.start()) + 1
                line_end = ev["out"].find("\n", m.end())
                err_line = ev["out"][line_start : None if line_end == -1 else line_end]
            sig = re.sub(r"\b\d+\b", "#", (err_line or ev["out"][-120:])[:120])
            if seen_err_sigs.get(sig, 0) >= 2:
                continue
            seen_err_sigs[sig] = seen_err_sigs.get(sig, 0) + 1

            is_toolchain = bool(
                TOOLCHAIN_RE.search(ev["out"])
                or (
                    TOOLCHAIN_RE.search(ev["raw_cmd"])
                    and not re.search(
                        r"\b(KeyError|IndexError|FileNotFoundError|JSONDecodeError)\b|"
                        r"got an unexpected keyword argument|takes \d+ positional|"
                        r"could not be broadcast|cannot reshape|unexpected '\{'",
                        ev["out"],
                    )
                )
            )
            prio = 0 if is_toolchain else 1
            err_kws = _extract_error_keywords(ev["out"])
            _mark(pos, prio)
            recovery_keywords.setdefault(pos, set()).update(err_kws)
            # Include up to 2 subsequent successful commands as recovery context
            recovered = 0
            for nxt in range(pos + 1, min(len(events), pos + 6)):
                if events[nxt]["kind"] == "command" and not events[nxt]["is_err"]:
                    _mark(nxt, prio)
                    recovery_keywords.setdefault(nxt, set()).update(err_kws)
                    recovered += 1
                    if recovered >= 2:
                        break
                elif events[nxt]["kind"] in ("agent_message", "file_change"):
                    _mark(nxt, prio)
            # Include preceding agent message if immediately before the error
            if pos > 0 and events[pos - 1]["kind"] == "agent_message":
                _mark(pos - 1, prio)

    def _format_event(pos: int, ev: dict[str, Any]) -> str:
        ln = ev["line"]
        if ev["kind"] == "agent_message":
            return f"L{ln} [AGENT]: {ev['text']}"
        if ev["kind"] == "file_change":
            return f"L{ln} [FILE_CHANGE]: {ev['text']}"
        if ev["kind"] in ("router_error", "codex_error"):
            return f"L{ln} [ERR]: {ev['text']}"
        tag = "CMD_FAIL" if ev["is_err"] else "CMD_OK"
        cmd_str = _compact_cmd(
            ev["raw_cmd"],
            is_recovery=(not ev["is_err"] and pos in recovery_keywords),
            err_keywords=recovery_keywords.get(pos),
        )
        chunk = f"L{ln} [{tag} ec={ev['exit_code']}]: {cmd_str}"
        if ev["out"]:
            chunk += f"\n  OUT: {ev['out']}"
        return chunk

    formatted: dict[int, str] = {pos: _format_event(pos, events[pos]) for pos in priority_map}
    selected_positions: set[int] = set()
    total_chars = 0
    truncated = False

    # Pass 1: select priority-0 (toolchain) events across the entire log; Pass 2: fill with priority-1
    for target_prio in (0, 1):
        for pos in sorted(p for p, pr in priority_map.items() if pr == target_prio):
            cost = len(formatted[pos]) + 2
            if total_chars + cost > max_chars:
                truncated = True
                continue
            selected_positions.add(pos)
            total_chars += cost

    rendered = [formatted[pos] for pos in sorted(selected_positions)]
    if truncated:
        rendered.append(
            f"... [budgeted: selected {len(selected_positions)}/{len(priority_map)} error/recovery events "
            f"within {max_chars} chars across {len(raw_lines)} log lines]"
        )

    return "\n".join(rendered)


def parse_existing_pitfalls(pitfalls_path: Path) -> tuple[str, list[PitfallEntry], str]:
    """Parse pitfalls.md into (prefix_with_start_marker, entries, end_marker_with_suffix)."""
    if not pitfalls_path.is_file():
        header = (
            "# Verified Toolchain Pitfalls & Fixes\n\n"
            "Curated, task-agnostic pitfalls distilled from verified runs.\n\n"
            f"{START_MARKER}\n"
        )
        return header, [], f"{END_MARKER}\n"

    text = pitfalls_path.read_text(encoding="utf-8")
    if START_MARKER not in text or END_MARKER not in text:
        raise ValueError(
            f"{pitfalls_path} is missing required markers {START_MARKER} / {END_MARKER}"
        )

    start_idx = text.index(START_MARKER) + len(START_MARKER)
    end_idx = text.index(END_MARKER)
    prefix = text[:start_idx].rstrip("\n") + "\n"
    body = text[start_idx:end_idx].strip()
    suffix = text[end_idx:]

    entries: list[PitfallEntry] = []
    if not body:
        return prefix, entries, suffix

    blocks = re.split(r"\n(?=### \[)", body)
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        m = ENTRY_HEADER_RE.match(lines[0])
        if not m:
            continue
        slug, title = m.group(1), m.group(2).strip()
        fields: dict[str, str] = {}
        for ln in lines[1:]:
            fm = re.match(r"^- \*\*(Tool|Symptom|Root Cause|Fix)\*\*:\s*(.+)$", ln)
            if fm:
                fields[fm.group(1)] = fm.group(2).strip()
        entries.append(
            PitfallEntry(
                slug=slug,
                title=title,
                tool=fields.get("Tool", "Unknown"),
                symptom=fields.get("Symptom", ""),
                root_cause=fields.get("Root Cause", ""),
                fix=fields.get("Fix", ""),
            )
        )
    return prefix, entries, suffix


def render_pitfalls_file(prefix: str, entries: list[PitfallEntry], suffix: str) -> str:
    body = "\n\n".join(e.render_markdown() for e in entries)
    if body:
        body += "\n"
    return f"{prefix}{body}{suffix}"


STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "has",
        "have", "are", "was", "were", "not", "when", "where", "which", "your",
        "before", "after", "near", "little", "more", "one", "all", "can",
        "will", "its", "their", "they", "them", "been", "being", "than",
    }
)


def _token_set(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9_]{3,}", text.lower())
        if t not in STOPWORDS
    }


def _similarity(a: set[str], b: set[str]) -> tuple[float, float]:
    if not a or not b:
        return 0.0, 0.0
    inter = len(a & b)
    jaccard = inter / len(a | b)
    overlap = inter / min(len(a), len(b))
    return jaccard, overlap


def _normalize_slug(slug: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", slug.lower().strip()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned[:64]


def gate_and_deduplicate(
    candidates: list[dict[str, Any]],
    existing: list[PitfallEntry],
    max_new: int,
    max_entries: int,
) -> tuple[list[PitfallEntry], list[tuple[dict[str, Any], str]]]:
    """Apply deterministic schema, deduplication, and cap gates."""
    accepted: list[PitfallEntry] = []
    rejected: list[tuple[dict[str, Any], str]] = []

    seen_slugs = {e.slug for e in existing}
    existing_tokens = [
        (e.slug, _token_set(f"{e.title} {e.symptom} {e.root_cause}")) for e in existing
    ]

    for raw in candidates:
        if not isinstance(raw, dict):
            rejected.append(({"raw": str(raw)}, "not a JSON object"))
            continue

        slug = _normalize_slug(str(raw.get("id", "")))
        title = str(raw.get("title", "")).strip()
        tool = str(raw.get("tool", "")).strip()
        symptom = str(raw.get("symptom", "")).strip()
        root_cause = str(raw.get("root_cause", "")).strip()
        fix = str(raw.get("fix", "")).strip()
        evidence = str(raw.get("evidence", "")).strip()

        if not all([slug, title, tool, symptom, root_cause, fix]):
            rejected.append((raw, "missing required field(s)"))
            continue
        if not evidence:
            rejected.append((raw, "missing trace evidence"))
            continue
        if len(title) > 120:
            title = title[:117] + "..."
        if slug in seen_slugs:
            rejected.append((raw, f"duplicate slug '{slug}'"))
            continue

        cand_tok = _token_set(f"{title} {symptom} {root_cause}")
        dup_match = None
        for eslug, etok in existing_tokens:
            jac, ovl = _similarity(cand_tok, etok)
            if jac >= 0.45 or ovl >= 0.65:
                dup_match = eslug
                break
        if dup_match:
            rejected.append((raw, f"high lexical overlap with existing '{dup_match}'"))
            continue

        if len(accepted) >= max_new:
            rejected.append((raw, f"exceeds --max-new={max_new} per trial"))
            continue
        if len(existing) + len(accepted) >= max_entries:
            rejected.append((raw, f"exceeds --max-entries={max_entries} total cap"))
            continue

        entry = PitfallEntry(
            slug=slug,
            title=title,
            tool=tool,
            symptom=symptom,
            root_cause=root_cause,
            fix=fix,
            evidence=evidence,
        )
        accepted.append(entry)
        seen_slugs.add(slug)
        existing_tokens.append((slug, cand_tok))

    return accepted, rejected


def load_llm_settings(config_path: Path) -> dict[str, str]:
    """Load default model, base_url, api_key env name, wire_api, and reasoning effort from codex TOML."""
    defaults = {
        "model": "qwen38-flash",
        "base_url": "http://127.0.0.1:8000/v1",
        "env_key": "DGX_API_KEY",
        "wire_api": "chat",
        "reasoning_effort": "xhigh",
    }
    if not config_path.is_file():
        return defaults
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("model"):
        defaults["model"] = str(cfg["model"])
    if cfg.get("model_reasoning_effort"):
        defaults["reasoning_effort"] = str(cfg["model_reasoning_effort"])
    provider_name = cfg.get("model_provider")
    providers = cfg.get("model_providers") or {}
    if provider_name and provider_name in providers:
        prov = providers[provider_name]
        if prov.get("base_url"):
            defaults["base_url"] = str(prov["base_url"]).rstrip("/")
        if prov.get("env_key"):
            defaults["env_key"] = str(prov["env_key"])
        if prov.get("wire_api"):
            defaults["wire_api"] = str(prov["wire_api"])
    return defaults


def _should_bypass_proxy(url: str) -> bool:
    """Return True for private/loopback hosts or hosts matching NO_PROXY (including glob patterns).

    Python's stdlib urllib.request.proxy_bypass() does not support wildcard IP globs such as
    `192.168.*` or `10.*` commonly set in Linux/Clash NO_PROXY variables, which otherwise routes
    LAN LLM endpoints through HTTP_PROXY and causes hangs/timeouts.
    """
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if not host:
        return False
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or not ip.is_global:
            return True
    except ValueError:
        ip = None

    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    for raw_pat in no_proxy.split(","):
        pat = raw_pat.strip().lower()
        if not pat:
            continue
        if pat == "*":
            return True
        if "/" in pat and ip is not None:
            try:
                if ip in ipaddress.ip_network(pat, strict=False):
                    return True
            except ValueError:
                pass
        if "*" in pat or "?" in pat:
            if fnmatch.fnmatch(host, pat):
                return True
        bare = pat.lstrip(".")
        if host == bare or host.endswith("." + bare):
            return True
    return False


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    if _should_bypass_proxy(url):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _http_post_json(url: str, payload: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = _build_opener(url)
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_stream_text(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    timeout: int,
) -> str:
    """POST with SSE streaming so socket timeout guards per-chunk stalls rather than total latency.

    Falls back to standard JSON parsing if the server returns application/json.
    """
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = _build_opener(url)
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            data = json.loads(resp.read().decode("utf-8"))
            return _extract_response_text(data)

        content_parts: list[str] = []
        completed_text: str | None = None
        reasoning_chars = 0
        output_chars = 0
        last_reported = 0

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Chat Completions SSE chunk
            choices = evt.get("choices")
            if isinstance(choices, list) and choices:
                delta = choices[0].get("delta") or {}
                r_piece = delta.get("reasoning") or delta.get("reasoning_content")
                if isinstance(r_piece, str) and r_piece:
                    reasoning_chars += len(r_piece)
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    content_parts.append(piece)
                    output_chars += len(piece)
                total_seen = reasoning_chars + output_chars
                if total_seen - last_reported >= 2000:
                    print(
                        f"    [stream] reasoning={reasoning_chars} chars, output={output_chars} chars",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_reported = total_seen
                continue

            # Responses API SSE events
            etype = evt.get("type")
            if etype == "response.reasoning_text.delta":
                r_txt = evt.get("delta")
                if isinstance(r_txt, str) and r_txt:
                    reasoning_chars += len(r_txt)
            elif etype == "response.output_text.delta":
                delta_txt = evt.get("delta")
                if isinstance(delta_txt, str) and delta_txt:
                    content_parts.append(delta_txt)
                    output_chars += len(delta_txt)
            elif etype in ("response.completed", "response.incomplete"):
                if isinstance(evt.get("response"), dict):
                    try:
                        completed_text = _extract_response_text(evt["response"])
                    except ValueError:
                        pass
                break
            elif etype == "response.failed":
                err = (evt.get("response") or {}).get("error") or evt
                raise RuntimeError(f"Responses API failed: {err}")

            total_seen = reasoning_chars + output_chars
            if total_seen - last_reported >= 2000:
                print(
                    f"    [stream] reasoning={reasoning_chars} chars, output={output_chars} chars",
                    file=sys.stderr,
                    flush=True,
                )
                last_reported = total_seen

        if reasoning_chars or output_chars:
            print(
                f"    [stream] done: reasoning={reasoning_chars} chars, output={output_chars} chars",
                file=sys.stderr,
                flush=True,
            )

        if content_parts:
            return "".join(content_parts)
        if completed_text is not None:
            return completed_text
        raise ValueError(
            f"SSE stream ended without output text (reasoning={reasoning_chars} chars; "
            "try increasing --max-tokens or setting --reasoning-effort low)"
        )


def _extract_response_text(resp: dict[str, Any]) -> str:
    # Chat completions format
    if "choices" in resp and resp["choices"]:
        msg = resp["choices"][0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
    # Responses API format
    if isinstance(resp.get("output_text"), str):
        return resp["output_text"]
    if isinstance(resp.get("output"), list):
        parts: list[str] = []
        for item in resp["output"]:
            if not isinstance(item, dict) or item.get("type") == "reasoning":
                continue
            for c in item.get("content") or []:
                if (
                    isinstance(c, dict)
                    and c.get("type") in (None, "output_text", "text")
                    and isinstance(c.get("text"), str)
                ):
                    parts.append(c["text"])
        if parts:
            return "\n".join(parts)
    raise ValueError(f"Unrecognized LLM response payload keys: {list(resp.keys())}")


def call_distiller_llm(
    base_url: str,
    model: str,
    api_key: str,
    user_prompt: str,
    api_mode: str = "auto",
    preferred_api: str = "chat",
    stream: bool = True,
    temperature: float = 0.6,
    max_tokens: int = 8192,
    reasoning_effort: str = "xhigh",
    timeout: int = 300,
) -> list[dict[str, Any]]:
    base = base_url.rstrip("/")

    def call_chat() -> str:
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if stream:
            payload["stream"] = True
            return _http_post_stream_text(f"{base}/chat/completions", payload, api_key, timeout)
        resp = _http_post_json(f"{base}/chat/completions", payload, api_key, timeout)
        return _extract_response_text(resp)

    def call_responses() -> str:
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "instructions": SYSTEM_PROMPT,
            "input": user_prompt,
        }
        if reasoning_effort in ("low", "medium", "xhigh"):
            payload["reasoning"] = {"effort": reasoning_effort}
        if stream:
            payload["stream"] = True
            return _http_post_stream_text(f"{base}/responses", payload, api_key, timeout)
        resp = _http_post_json(f"{base}/responses", payload, api_key, timeout)
        return _extract_response_text(resp)

    def _run_with_fallback(first, second) -> str:
        try:
            return first()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 405, 422):
                return second()
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code} from {exc.url}: {body}") from exc

    if api_mode == "chat":
        raw_text = call_chat()
    elif api_mode == "responses":
        raw_text = call_responses()
    else:
        if preferred_api == "responses":
            raw_text = _run_with_fallback(call_responses, call_chat)
        else:
            raw_text = _run_with_fallback(call_chat, call_responses)

    return _parse_json_array(raw_text)


def _parse_json_array(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    # Strip <think>...</think> reasoning tags if emitted by local reasoning models
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    # Locate outer JSON array
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"LLM output did not contain a JSON array:\n{text[:500]}")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("Parsed JSON root is not a list")
    return parsed


def build_user_prompt(
    trial: TrialInfo,
    digest: str,
    skill_text: str,
    existing_pitfalls_text: str,
    max_new: int,
) -> str:
    return (
        f"## Trial Metadata\n"
        f"- trial: {trial.trial_name}\n"
        f"- task: {trial.task_name}\n"
        f"- verifier_reward: {trial.reward}\n"
        f"- max_new_entries: {max_new}\n\n"
        f"## Existing SKILL.md (DO NOT DUPLICATE)\n"
        f"{skill_text.strip()}\n\n"
        f"## Existing references/pitfalls.md (DO NOT DUPLICATE)\n"
        f"{existing_pitfalls_text.strip()}\n\n"
        f"## Failure & Recovery Trace Digest\n"
        f"{digest}\n"
    )


def write_audit_report(
    report_path: Path,
    trial: TrialInfo,
    accepted: list[PitfallEntry],
    rejected: list[tuple[dict[str, Any], str]],
    applied: bool,
) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        f"# Distilled Lessons ({trial.trial_name})",
        "",
        f"- **Generated (UTC)**: {ts}",
        f"- **Task**: {trial.task_name}",
        f"- **Verifier Reward**: {trial.reward}",
        f"- **Applied to pitfalls.md**: {applied}",
        "",
        f"## Accepted ({len(accepted)})",
        "",
    ]
    if not accepted:
        lines.append("_None_")
    else:
        for e in accepted:
            lines.append(e.render_markdown())
            lines.append(f"- **Evidence**: {e.evidence}")
            lines.append("")

    lines.extend(["", f"## Rejected by Gate ({len(rejected)})", ""])
    if not rejected:
        lines.append("_None_")
    else:
        for raw, reason in rejected:
            slug = raw.get("id", "<no-id>")
            title = raw.get("title", "<no-title>")
            lines.append(f"- `{slug}` ({title}): **{reason}**")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Distill verified, task-agnostic toolchain pitfalls from Harbor trial logs."
    )
    p.add_argument(
        "target",
        type=Path,
        help="Path to a Harbor job dir (jobs/<job>) or trial dir (jobs/<job>/<trial>).",
    )
    p.add_argument(
        "--pitfalls-file",
        type=Path,
        default=repo_root / "skills/cfd-api-reference/references/pitfalls.md",
        help="Target pitfalls markdown file.",
    )
    p.add_argument(
        "--skill-file",
        type=Path,
        default=repo_root / "skills/cfd-api-reference/SKILL.md",
        help="Main SKILL.md passed to the distiller for deduplication.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=repo_root / "codex-mcp-config.toml",
        help="Codex TOML config to infer default model/provider endpoint.",
    )
    p.add_argument("--base-url", default=None, help="Override OpenAI-compatible API base URL.")
    p.add_argument("--model", default=None, help="Override distiller model name.")
    p.add_argument("--api-key", default=None, help="Override API key (else reads env var from config).")
    p.add_argument(
        "--api-mode",
        choices=("auto", "chat", "responses"),
        default="auto",
        help="API endpoint style (default: auto tries /chat/completions then /responses).",
    )
    p.add_argument(
        "--min-reward",
        type=float,
        default=1.0,
        help="Minimum verifier reward required to distill a trial (default: 1.0).",
    )
    p.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Bypass verifier reward gate (NOT recommended for --apply).",
    )
    p.add_argument(
        "--max-new",
        type=int,
        default=3,
        help="Max new pitfall entries accepted per trial (default: 3).",
    )
    p.add_argument(
        "--max-entries",
        type=int,
        default=20,
        help="Max total entries retained in pitfalls.md (default: 20).",
    )
    p.add_argument(
        "--max-trace-chars",
        type=int,
        default=60000,
        help="Character budget for the extracted failure/recovery trace digest (default: 60000).",
    )
    p.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract and print the failure/recovery digest without calling an LLM.",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="Write accepted pitfalls to --pitfalls-file (default is dry-run diff only).",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="HTTP read timeout in seconds (per SSE chunk when streaming; default: 300).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum completion tokens (including reasoning tokens; default: 8192).",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6; avoids greedy repetition loops on Qwen3 reasoning models).",
    )
    p.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "xhigh"),
        default="xhigh",
        help="Reasoning effort for reasoning models (default: xhigh).",
    )
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming and wait for a single JSON response body.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trials = discover_trials(args.target)
    if not trials:
        print(f"No trials with agent/codex.txt found under {args.target}", file=sys.stderr)
        return 1

    llm_cfg = load_llm_settings(args.config)
    base_url = args.base_url or llm_cfg["base_url"]
    model = args.model or llm_cfg["model"]
    api_key = args.api_key if args.api_key is not None else os.environ.get(llm_cfg["env_key"], "")

    prefix, existing_entries, suffix = parse_existing_pitfalls(args.pitfalls_file)
    original_text = (
        args.pitfalls_file.read_text(encoding="utf-8")
        if args.pitfalls_file.is_file()
        else render_pitfalls_file(prefix, existing_entries, suffix)
    )
    skill_text = args.skill_file.read_text(encoding="utf-8") if args.skill_file.is_file() else ""

    working_entries = list(existing_entries)
    total_accepted = 0

    for trial in trials:
        print(
            f"[trial] {trial.trial_name} | task={trial.task_name} | "
            f"reward={trial.reward} | exc={trial.exception_type}"
        )
        if not args.allow_unverified:
            if trial.reward is None or trial.reward < args.min_reward:
                print(
                    f"  -> SKIPPED by reward gate (reward={trial.reward} < {args.min_reward}). "
                    "Use --allow-unverified to inspect anyway."
                )
                continue

        digest = extract_failure_recovery_digest(trial.codex_log, max_chars=args.max_trace_chars)
        if args.extract_only:
            out_path = trial.trial_dir / "failure_digest.txt"
            out_path.write_text(digest, encoding="utf-8")
            print(f"  -> Wrote digest ({len(digest)} chars) to {out_path}")
            continue

        current_pitfalls_text = render_pitfalls_file(prefix, working_entries, suffix)
        user_prompt = build_user_prompt(
            trial=trial,
            digest=digest,
            skill_text=skill_text,
            existing_pitfalls_text=current_pitfalls_text,
            max_new=args.max_new,
        )

        preferred_api = llm_cfg.get("wire_api", "chat")
        effective_mode = preferred_api if args.api_mode == "auto" else args.api_mode
        print(
            f"  -> Calling distiller LLM ({model} @ {base_url}, mode={effective_mode}, "
            f"stream={not args.no_stream}, reasoning={args.reasoning_effort}, "
            f"max_tokens={args.max_tokens}, digest={len(digest)} chars)..."
        )
        candidates = call_distiller_llm(
            base_url=base_url,
            model=model,
            api_key=api_key,
            user_prompt=user_prompt,
            api_mode=args.api_mode,
            preferred_api=preferred_api,
            stream=not args.no_stream,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
        )
        accepted, rejected = gate_and_deduplicate(
            candidates=candidates,
            existing=working_entries,
            max_new=args.max_new,
            max_entries=args.max_entries,
        )
        working_entries.extend(accepted)
        total_accepted += len(accepted)

        audit_path = trial.trial_dir / "distilled_lessons.md"
        write_audit_report(audit_path, trial, accepted, rejected, applied=bool(args.apply and accepted))
        print(
            f"  -> Accepted: {len(accepted)}, Rejected: {len(rejected)} "
            f"(audit: {audit_path})"
        )

    if args.extract_only:
        return 0

    if total_accepted == 0:
        print("\nNo new pitfalls accepted. pitfalls.md unchanged.")
        return 0

    updated_text = render_pitfalls_file(prefix, working_entries, suffix)
    diff = "".join(
        difflib.unified_diff(
            original_text.splitlines(keepends=True),
            updated_text.splitlines(keepends=True),
            fromfile=str(args.pitfalls_file),
            tofile=f"{args.pitfalls_file} (proposed)",
        )
    )
    print("\n" + diff)

    if args.apply:
        atomic_write(args.pitfalls_file, updated_text)
        print(f"Applied {total_accepted} new entry(ies) to {args.pitfalls_file}.")
    else:
        print("Dry-run only. Re-run with --apply to write changes to pitfalls.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
