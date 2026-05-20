"""Recovery LangGraph — finish the Neo4j → FalkorDB migration deterministically.

The previous Qwen-driven `canonical_engineering` sweeps left the pac-student-platform
in a half-migrated state with ~30+ broken `dict(node)` / `dict(row)` sites
across "migrated" files, plus 4 live files still using `get_neo4j()` / sessions,
plus a non-existent `falkordb==2.0.0` pin.

This module replaces that with a small dedicated LangGraph:

    pin_requirement  →  write_helpers  →  scan_codebase
                                              │
                                              ▼
                       classify_dict_sites  →  apply_dict_fixes
                                              │
                                              ▼
                       migrate_remaining_files  →  verify  →  report

Every node is a deterministic Python function (no LLM). On unresolvable
ambiguity a node populates `state["escalations"]` and the graph still
reaches the report node so we get a full accounting.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import libcst as cst
from langgraph.graph import END, START, StateGraph


REPO = Path("/mnt/projects/dev/pac-student-platform")
APP_DIR = REPO / "app"
HELPERS_PATH = APP_DIR / "falkordb_helpers.py"
REQUIREMENTS = REPO / "requirements.txt"

# Files that may legitimately still import get_neo4j (the stub + the migration script).
IGNORE_UNMIGRATED = {
    "app/neo4j_driver.py",
    "app/scripts/migrate_neo4j_to_falkordb.py",
}


# ─────────────────────── state ───────────────────────


class State(TypedDict, total=False):
    log: list[str]
    errors: list[str]
    # Discovery
    unmigrated_files: list[str]              # files still using get_neo4j/session
    dict_sites: list[dict]                   # raw grep hits for dict(x) candidates
    classified_sites: list[dict]             # after libcst classification
    # Application
    edits_applied: int
    files_touched: list[str]
    escalations: list[dict]                  # sites we refused to auto-fix
    # Verification
    parse_failures: list[dict]
    leftover_unmigrated: list[str]
    leftover_dict_node: list[dict]
    dangling_imports: list[dict]
    # Control
    abort: bool


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(state: State, msg: str) -> State:
    state.setdefault("log", []).append(f"{_now()} {msg}")
    print(msg, flush=True)
    return state


def _err(state: State, msg: str) -> State:
    state.setdefault("errors", []).append(f"{_now()} {msg}")
    print(f"ERROR: {msg}", flush=True)
    return state


# ─────────────────────── node 1: pin requirement ───────────────────────


def n_pin_requirement(state: State) -> State:
    text = REQUIREMENTS.read_text()
    if "falkordb==2.0.0" in text:
        REQUIREMENTS.write_text(text.replace("falkordb==2.0.0", "falkordb==1.6.1"))
        return _log(state, "pin: requirements.txt falkordb 2.0.0 → 1.6.1")
    if "falkordb==1.6.1" in text:
        return _log(state, "pin: already at falkordb==1.6.1")
    return _err(state, "pin: no falkordb pin found in requirements.txt — investigate")


# ─────────────────────── node 2: write helpers ───────────────────────


HELPERS_SRC = '''"""FalkorDB result helpers — bridge over the Neo4j → FalkorDB migration.

Neo4j Records support `dict(r)` and `r["key"]`. FalkorDB result_set rows are
positional lists keyed against `result.header` (a list of `[type, name]` pairs).
Node objects are NOT iterable — properties live on `.properties`. These helpers
paper over the shape mismatch so calling code can keep its dict semantics.
"""

from typing import Any


def header_names(result) -> list[str]:
    """Extract column names from a FalkorDB QueryResult header."""
    return [h[1] for h in (getattr(result, "header", None) or [])]


def rows_to_dicts(result) -> list[dict]:
    """Convert a FalkorDB QueryResult to a list of {column_name: value} dicts."""
    cols = header_names(result)
    return [dict(zip(cols, row)) for row in (result.result_set or [])]


def first_dict(result) -> dict | None:
    """First row of result as a dict, or None if empty."""
    rows = result.result_set or []
    if not rows:
        return None
    return dict(zip(header_names(result), rows[0]))


def node_props(value: Any) -> dict:
    """Return properties from a FalkorDB Node (or pass through a dict)."""
    props = getattr(value, "properties", None)
    if isinstance(props, dict):
        return dict(props)
    if isinstance(value, dict):
        return dict(value)
    return {}
'''


def n_write_helpers(state: State) -> State:
    try:
        ast.parse(HELPERS_SRC)
    except SyntaxError as e:
        return _err(state, f"helpers: built-in source failed parse: {e}")
    HELPERS_PATH.write_text(HELPERS_SRC)
    return _log(state, f"helpers: wrote {HELPERS_PATH} ({len(HELPERS_SRC)} bytes)")


# ─────────────────────── node 3: scan codebase ───────────────────────


def _grep(pattern: str, *, regex: bool = True) -> list[str]:
    """Run grep -rn in REPO/app; return list of 'file:line:content' lines."""
    flag = "-rnE" if regex else "-rn"
    try:
        out = subprocess.check_output(
            ["grep", flag, pattern, "app/"], cwd=REPO, text=True
        )
    except subprocess.CalledProcessError as e:
        if e.returncode == 1:  # no matches
            return []
        raise
    return [ln for ln in out.splitlines() if ln.strip()]


# Match `dict(...)` only when not preceded by an identifier char (avoids
# matching inside `first_dict(`, `defaultdict(`, `node_props_dict(`, etc.).
DICT_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_])dict\(\s*([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*\)"
)


def n_scan_codebase(state: State) -> State:
    # Unmigrated files: still use get_neo4j() or driver.session(
    unmig_lines = _grep(r"get_neo4j\(\)|driver\.session\(")
    files = sorted({ln.split(":", 1)[0] for ln in unmig_lines})
    files = [f for f in files if f not in IGNORE_UNMIGRATED]
    state["unmigrated_files"] = files
    _log(state, f"scan: {len(files)} unmigrated files: {files}")

    # Broken dict() candidates. Use a python-side word-boundary filter — grep -E
    # doesn't support lookbehind, so we over-match then filter with DICT_CALL_RE.
    raw = _grep(r"dict\(\s*[a-zA-Z_][a-zA-Z0-9_]*(\s*\[\s*[0-9]+\s*\])?\s*\)")
    sites: list[dict] = []
    skip_substrings = (
        "dict(zip", "dict(self.", "dict(props", "dict(asyncio",
        "dict(json", "dict(payload", "dict(parsed", "dict(config",
        "dict(item", "dict(self,",
    )
    for line in raw:
        try:
            fpath, lineno, content = line.split(":", 2)
        except ValueError:
            continue
        # True word-boundary check.
        if not DICT_CALL_RE.search(content):
            continue
        if any(s in content for s in skip_substrings):
            continue
        # Skip our own helper module.
        if fpath.endswith("falkordb_helpers.py"):
            continue
        sites.append({
            "file": fpath,
            "line": int(lineno),
            "content": content.strip(),
        })
    state["dict_sites"] = sites
    return _log(state, f"scan: {len(sites)} candidate dict() sites for classification")


# ─────────────────────── node 4: classify dict sites with libcst ───────────────────────


@dataclass
class ColumnInfo:
    """What we learned about a `RETURN` clause from a parsed Cypher string."""
    names: list[str]      # column aliases (after `AS`) or fallback positional names
    is_node: list[bool]   # heuristic: True if the expression looks like a bare identifier (likely a node binding)


def _parse_return_columns(cypher: str) -> ColumnInfo | None:
    """Very rough parser to extract RETURN clause column names + node-ness.

    Returns None if we can't confidently parse.
    """
    if not cypher:
        return None
    # Find the last RETURN clause (case insensitive). Stop at common Cypher keywords.
    m = re.search(
        r"\bRETURN\b(.+?)(?:\bORDER\s+BY\b|\bLIMIT\b|\bSKIP\b|\bUNION\b|$)",
        cypher, flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    body = m.group(1).strip().rstrip(",")
    # Split on commas, but respect parens.
    parts: list[str] = []
    depth = 0
    cur = []
    for ch in body:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    if not parts:
        return None

    names: list[str] = []
    is_node: list[bool] = []
    for i, p in enumerate(parts):
        # Detect "expr AS alias"
        m_as = re.search(r"\bAS\b\s+(\w+)\s*$", p, flags=re.IGNORECASE)
        if m_as:
            names.append(m_as.group(1))
            expr = p[:m_as.start()].strip()
        else:
            # Fallback: use the expression itself (without dots, etc.)
            expr = p.strip()
            # If it's a bare identifier we can call that the column name.
            bare = re.fullmatch(r"[a-zA-Z_]\w*", expr)
            names.append(bare.group(0) if bare else f"col{i}")
        # Heuristic: if expr is a bare identifier (no dot, no paren) it's a node binding.
        is_node.append(bool(re.fullmatch(r"[a-zA-Z_]\w*", expr)))
    return ColumnInfo(names=names, is_node=is_node)


class _DictSiteClassifier(cst.CSTVisitor):
    """Walks a module and records context for every `dict(IDENT[...]?)` call.

    Tracks two facts per site:
      - Where IDENT was last assigned (we look at the immediate enclosing scope)
      - If that assignment was something like `IDENT = some.query(<cypher>, ...).result_set`
        or `IDENT = some.query(<cypher>, ...)`, we extract the cypher string for column
        classification.
    """

    def __init__(self, source_lines: list[str]):
        super().__init__()
        self.source_lines = source_lines
        self.sites: list[dict] = []
        # variable_name → metadata about last seen assignment in current scope window
        # We don't do real scope analysis; we collect every assignment and at lookup
        # time pick the nearest preceding one.
        self.assignments: list[dict] = []  # {line, name, kind, cypher}

    def visit_Assign(self, node: cst.Assign) -> None:
        if len(node.targets) != 1:
            return
        target = node.targets[0].target
        if not isinstance(target, cst.Name):
            return
        name = target.value
        line = self.get_metadata(cst.metadata.PositionProvider, node).start.line if False else 0
        # We don't have metadata wrapper; fallback to line-search using source.
        kind, cypher = self._classify_assignment_value(node.value)
        self.assignments.append({
            "line": self._line_of(node),
            "name": name,
            "kind": kind,
            "cypher": cypher,
        })

    def _line_of(self, node: cst.CSTNode) -> int:
        # libcst without metadata wrapper has no line info. We fall back to
        # comparing source text. Caller will pass us a Module-wrapped tree.
        return -1

    def _classify_assignment_value(self, value: cst.BaseExpression) -> tuple[str, str]:
        """Return ('rows'|'result'|'first_row'|'node'|'unknown', cypher_or_empty)."""
        # Pattern: graph.query(...).result_set
        if isinstance(value, cst.Attribute) and isinstance(value.attr, cst.Name) \
                and value.attr.value == "result_set":
            call = value.value
            if isinstance(call, cst.Call):
                cypher = self._extract_first_str_arg(call)
                return ("rows", cypher)
        # Pattern: graph.query(...)
        if isinstance(value, cst.Call):
            func = value.func
            if isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name) \
                    and func.attr.value == "query":
                cypher = self._extract_first_str_arg(value)
                return ("result", cypher)
        # Pattern: result.result_set[0] or result.result_set[0] if ... else None
        if isinstance(value, cst.Subscript):
            base = value.value
            if isinstance(base, cst.Attribute) and isinstance(base.attr, cst.Name) \
                    and base.attr.value == "result_set":
                return ("first_row", "")
        if isinstance(value, cst.IfExp):
            # Common shape: `result.result_set[0] if result.result_set else None`
            body = value.body
            if isinstance(body, cst.Subscript) and isinstance(body.value, cst.Attribute) \
                    and isinstance(body.value.attr, cst.Name) \
                    and body.value.attr.value == "result_set":
                return ("first_row", "")
        return ("unknown", "")

    @staticmethod
    def _extract_first_str_arg(call: cst.Call) -> str:
        if not call.args:
            return ""
        first = call.args[0].value
        if isinstance(first, cst.SimpleString):
            return ast.literal_eval(first.value)
        if isinstance(first, cst.ConcatenatedString):
            try:
                return ast.literal_eval(first.value if hasattr(first, "value") else "")
            except Exception:
                return ""
        # FormattedString and other shapes — skip.
        return ""


def _find_var_assignment(lines: list[str], var: str, before_line: int) -> tuple[int, str] | None:
    """Search up to 200 lines back for `var = <rhs>`. Returns (line, rhs) or None."""
    start = max(0, before_line - 201)
    pat = re.compile(rf"^\s*{re.escape(var)}\s*=\s*(.+)$")
    # Skip simple updates like `var = var + 1`; also skip type annotations.
    for i in range(before_line - 1, start - 1, -1):
        if i >= len(lines):
            continue
        m = pat.match(lines[i])
        if m:
            return (i + 1, m.group(1).rstrip())
    return None


def _trace_to_query(lines: list[str], var: str, before_line: int) -> ColumnInfo | None:
    """Try to follow `var` back to a `graph.query(QUERY)` and parse its RETURN columns.

    Handles up to two hops, e.g.:
        rows = graph.query(QUERY).result_set
        # … later …
        for r in rows:  ← we are here, want columns of QUERY
    or:
        result = graph.query(QUERY)
        rows = result.result_set
        # …
        for r in rows: …
    """
    seen: set[str] = set()
    current = var
    current_line = before_line
    for _ in range(3):
        if current in seen:
            return None
        seen.add(current)
        a = _find_var_assignment(lines, current, current_line)
        if a is None:
            return None
        assign_line, rhs = a
        # Pattern: graph.query("CYPHER" [...]).result_set    or    .query("...").result_set\
        m = re.search(r"graph\.query\s*\(\s*([\"\'])(.*)", rhs, flags=re.DOTALL)
        if m:
            cypher = _extract_triple_or_single_quoted(rhs)
            if cypher:
                return _parse_return_columns(cypher)
        # Multi-line graph.query: rhs is something like `graph.query(`. Stitch lines until close.
        if "graph.query(" in rhs:
            stitched = _stitch_query_call(lines, assign_line - 1)
            if stitched:
                col = _parse_return_columns(stitched)
                if col:
                    return col
        # Hop: rhs is `<var>.result_set` or `<var>.result_set[...]`
        m2 = re.match(r"([a-zA-Z_]\w*)\.result_set", rhs)
        if m2:
            current = m2.group(1)
            current_line = assign_line
            continue
        # No more hops we know how to follow.
        return None
    return None


def _extract_triple_or_single_quoted(rhs: str) -> str | None:
    """Pull the first string literal out of a graph.query(...) call, even if multi-line stitched."""
    # Try triple double-quoted, triple single-quoted, then plain quoted.
    for opener in ('"""', "'''", '"', "'"):
        idx = rhs.find("graph.query(")
        if idx == -1:
            return None
        start = rhs.find(opener, idx)
        if start == -1:
            continue
        end = rhs.find(opener, start + len(opener))
        if end == -1:
            continue
        return rhs[start + len(opener): end]
    return None


def _stitch_query_call(lines: list[str], start_idx: int) -> str | None:
    """Stitch a multi-line graph.query(...) call into one string and pull the cypher literal."""
    chunk = ""
    depth = 0
    started = False
    for j in range(start_idx, min(len(lines), start_idx + 60)):
        chunk += lines[j]
        for ch in lines[j]:
            if ch == "(":
                started = True
                depth += 1
            elif ch == ")":
                depth -= 1
                if started and depth == 0:
                    return _extract_triple_or_single_quoted(chunk)
    return None


def _find_enclosing_for(lines: list[str], var: str, at_line: int) -> tuple[int, str] | None:
    """Look back for an enclosing `for <var> in <iterable>:` line. Returns (line, iterable)."""
    pat = re.compile(rf"^\s*for\s+{re.escape(var)}\s+in\s+(.+?)\s*:\s*$")
    for i in range(at_line - 1, max(0, at_line - 200) - 1, -1):
        if i >= len(lines):
            continue
        m = pat.match(lines[i])
        if m:
            return (i + 1, m.group(1).strip())
    return None


def _classify_one_site(
    source: str,
    site: dict,
) -> dict:
    """Classify a single `dict(X)` site by looking at source context."""
    lines = source.splitlines()
    text = site["content"]
    m = DICT_CALL_RE.search(text)
    if not m:
        return {**site, "verdict": "unparseable", "reason": "dict() arg did not match"}
    ident = m.group(1)
    subscript = m.group(2)

    # Skip helper module — we wrote it.
    if site["file"].endswith("falkordb_helpers.py"):
        return {**site, "verdict": "helper_module", "ident": ident, "skip": True}
    # Skip migration script — uses real Neo4j.
    if site["file"].endswith("migrate_neo4j_to_falkordb.py"):
        return {**site, "verdict": "neo4j_migration_script", "ident": ident, "skip": True}

    # ─── Comprehension form: `dict(r) for r in <expr>` ─────────────────────
    comp_match = re.search(
        rf"dict\(\s*{re.escape(ident)}\s*\)\s+for\s+{re.escape(ident)}\s+in\s+(.+?)(?:[\]\)\}}]|$)",
        text,
    )
    if comp_match:
        rhs = comp_match.group(1).strip()
        if rhs.endswith(".result_set"):
            owner = rhs[: -len(".result_set")].strip()
            return {
                **site, "verdict": "comprehension_rows",
                "ident": ident, "iterable": rhs, "owner": owner,
            }
        if re.fullmatch(r"[a-zA-Z_]\w*", rhs):
            # Try to trace the iterable back to its underlying query so we can
            # inline column names.
            cols = _trace_to_query(lines, rhs, site["line"])
            if cols:
                return {
                    **site, "verdict": "comprehension_var_with_headers",
                    "ident": ident, "iterable": rhs,
                    "headers": cols.names, "is_node": cols.is_node,
                }
            return {
                **site, "verdict": "comprehension_var", "ident": ident, "iterable": rhs,
                "reason": "could not trace iterable to a graph.query() for headers",
            }
        return {**site, "verdict": "comprehension_unknown", "ident": ident, "iterable": rhs}

    # ─── Bare `dict(IDENT)` or `dict(IDENT[N])` ───────────────────────────
    a = _find_var_assignment(lines, ident, site["line"])
    if a is None:
        # Maybe IDENT is a loop variable: `for IDENT in <iterable>: ... dict(IDENT)`
        enc = _find_enclosing_for(lines, ident, site["line"])
        if enc is not None:
            _, iterable = enc
            if iterable.endswith(".result_set"):
                owner = iterable[: -len(".result_set")].strip()
                return {
                    **site, "verdict": "for_loop_rows",
                    "ident": ident, "owner": owner,
                }
            if re.fullmatch(r"[a-zA-Z_]\w*", iterable):
                cols = _trace_to_query(lines, iterable, enc[0])
                if cols:
                    return {
                        **site, "verdict": "for_loop_var_with_headers",
                        "ident": ident, "iterable": iterable,
                        "headers": cols.names, "is_node": cols.is_node,
                    }
                return {
                    **site, "verdict": "for_loop_var", "ident": ident,
                    "iterable": iterable,
                    "reason": "for-loop iterable couldn't be traced to a query",
                }
            return {
                **site, "verdict": "for_loop_complex", "ident": ident, "iterable": iterable,
            }
        return {**site, "verdict": "no_assignment_found", "ident": ident}

    assign_line, rhs = a

    # IDENT = X.result_set[0] if X.result_set else None  → first row, positional
    if re.search(r"\.result_set\[0\]\s+if\s+.+\.result_set\s+else\s+None", rhs):
        if subscript is not None:
            return {**site, "verdict": "first_row_column_node", "ident": ident,
                    "column_index": int(subscript)}
        # We need the columns of the underlying query.
        # Trace one hop: IDENT was assigned from <result>.result_set[0], find <result>.
        m_res = re.match(r"([a-zA-Z_]\w*)\.result_set\[0\]", rhs)
        if m_res:
            result_var = m_res.group(1)
            cols = _trace_to_query(lines, result_var, assign_line)
            if cols:
                return {**site, "verdict": "first_row_with_headers", "ident": ident,
                        "headers": cols.names, "is_node": cols.is_node}
        return {**site, "verdict": "first_row_no_headers", "ident": ident}

    if rhs.endswith(".result_set"):
        if subscript is not None:
            return {**site, "verdict": "rows_indexed", "ident": ident,
                    "column_index": int(subscript)}
        return {**site, "verdict": "rows_no_index", "ident": ident}

    if re.search(r"\b(?:graph|_graph)\.query\s*\(", rhs):
        return {**site, "verdict": "raw_result", "ident": ident, "assignment_line": assign_line}

    return {**site, "verdict": "unrecognized_shape", "ident": ident,
            "assignment_line": assign_line, "rhs": rhs[:120]}


def n_classify(state: State) -> State:
    classified: list[dict] = []
    cache: dict[str, str] = {}
    for site in state.get("dict_sites", []):
        fpath = REPO / site["file"]
        if fpath.as_posix() not in cache:
            try:
                cache[fpath.as_posix()] = fpath.read_text()
            except FileNotFoundError:
                continue
        classified.append(_classify_one_site(cache[fpath.as_posix()], site))
    state["classified_sites"] = classified

    # Summary
    by_verdict: dict[str, int] = {}
    for s in classified:
        by_verdict[s["verdict"]] = by_verdict.get(s["verdict"], 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(by_verdict.items()))
    return _log(state, f"classify: {summary}")


# ─────────────────────── node 5: apply dict() fixes ───────────────────────


def _last_top_level_import_line(content: str) -> int:
    """Return the (1-indexed) line number where the last top-level import statement ENDS.

    Uses ast so multi-line `from X import (a, b, c)` blocks count as one
    statement and we don't accidentally insert a new import inside their
    parentheses.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return 1
    last = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = getattr(node, "end_lineno", node.lineno) or node.lineno
            if end > last:
                last = end
    return last or 1


def _insert_after_imports(content: str, new_line: str) -> str:
    """Insert `new_line` immediately after the last top-level import."""
    target = _last_top_level_import_line(content)
    lines = content.splitlines()
    lines.insert(target, new_line)
    suffix = "\n" if content.endswith("\n") else ""
    return "\n".join(lines) + suffix


def _ensure_helper_import(content: str) -> str:
    """Make sure `from app.falkordb_helpers import ...` is present in the file."""
    if "from app.falkordb_helpers import" in content:
        return content
    return _insert_after_imports(
        content,
        "from app.falkordb_helpers import rows_to_dicts, first_dict, node_props",
    )


def n_apply_dict_fixes(state: State) -> State:
    classified = state.get("classified_sites", [])
    edits_applied = 0
    files_touched: set[str] = set()
    escalations: list[dict] = []

    # Group sites by file
    by_file: dict[str, list[dict]] = {}
    for s in classified:
        by_file.setdefault(s["file"], []).append(s)

    for fpath_rel, sites in by_file.items():
        fpath = REPO / fpath_rel
        content = fpath.read_text()
        original = content
        needs_import = False

        # We must apply edits from highest line number to lowest so line numbers
        # in `sites` remain valid for unique anchoring (we use exact-string find/replace,
        # but applying in reverse keeps content stable for anchor matching either way).
        sites_sorted = sorted(sites, key=lambda s: -s["line"])

        for s in sites_sorted:
            v = s["verdict"]
            line = s["line"]
            lines = content.splitlines()
            if s.get("skip"):
                continue
            if line - 1 >= len(lines):
                escalations.append({**s, "reason": "line out of bounds after prior edits"})
                continue
            line_text = lines[line - 1]

            new_line: str | None = None
            ident = s.get("ident", "")

            if v == "comprehension_rows":
                owner = s.get("owner", "")
                pat = re.compile(
                    rf"\[\s*dict\(\s*{re.escape(ident)}\s*\)\s+for\s+{re.escape(ident)}\s+in\s+{re.escape(owner)}\.result_set\s*\]"
                )
                if pat.search(line_text):
                    new_line = pat.sub(f"rows_to_dicts({owner})", line_text)
                    needs_import = True
                else:
                    escalations.append({**s, "reason": "comprehension_rows: pattern not matched"})
                    continue

            elif v in ("comprehension_var_with_headers", "for_loop_var_with_headers"):
                headers = s["headers"]
                cols_repr = "[" + ", ".join(repr(h) for h in headers) + "]"
                # Replace `dict(IDENT)` inside the line with `dict(zip(COLS, IDENT))`.
                old = f"dict({ident})"
                if line_text.count(old) == 1:
                    new_line = line_text.replace(old, f"dict(zip({cols_repr}, {ident}))")
                else:
                    escalations.append({**s, "reason": f"with_headers: dict({ident}) not unique"})
                    continue

            elif v == "for_loop_rows":
                # `dict(r)` in body of `for r in OWNER.result_set:` — we need OWNER's header.
                # Replace whole expression `dict(r)` with rows_to_dicts wouldn't fit; instead
                # we use dict(zip([h[1] for h in OWNER.header], r)).
                owner = s.get("owner", "")
                old = f"dict({ident})"
                if line_text.count(old) == 1:
                    repl = f"dict(zip([h[1] for h in {owner}.header], {ident}))"
                    new_line = line_text.replace(old, repl)
                else:
                    escalations.append({**s, "reason": "for_loop_rows: dict() not unique"})
                    continue

            elif v == "first_row_with_headers":
                headers = s["headers"]
                cols_repr = "[" + ", ".join(repr(h) for h in headers) + "]"
                old = f"dict({ident})"
                if line_text.count(old) == 1:
                    new_line = line_text.replace(old, f"dict(zip({cols_repr}, {ident}))")
                else:
                    escalations.append({**s, "reason": "first_row_with_headers: dict() not unique"})
                    continue

            elif v == "first_row_column_node":
                col_idx = s["column_index"]
                old = f"dict({ident}[{col_idx}])"
                if old in line_text:
                    new_line = line_text.replace(old, f"node_props({ident}[{col_idx}])")
                    needs_import = True
                else:
                    escalations.append({**s, "reason": "first_row_column_node: anchor missing"})
                    continue

            elif v == "rows_indexed":
                col_idx = s["column_index"]
                old = f"dict({ident}[{col_idx}])"
                if old in line_text:
                    new_line = line_text.replace(old, f"node_props({ident}[{col_idx}])")
                    needs_import = True
                else:
                    escalations.append({**s, "reason": "rows_indexed: anchor missing"})
                    continue

            elif v == "raw_result":
                old = f"dict({ident})"
                if old in line_text:
                    new_line = line_text.replace(old, f"first_dict({ident})")
                    needs_import = True
                else:
                    escalations.append({**s, "reason": "raw_result: anchor missing"})
                    continue

            else:
                escalations.append({**s, "reason": f"verdict {v} not auto-fixable"})
                continue

            if new_line is None or new_line == line_text:
                escalations.append({**s, "reason": "no-op after rewrite"})
                continue
            lines[line - 1] = new_line
            content = "\n".join(lines) + ("\n" if content.endswith("\n") else "")
            edits_applied += 1
            files_touched.add(fpath_rel)

        if content != original:
            if needs_import:
                content = _ensure_helper_import(content)
            # Final guard: must parse
            try:
                ast.parse(content)
            except SyntaxError as e:
                escalations.append({
                    "file": fpath_rel,
                    "reason": f"post-edit parse failed: {e}",
                    "rollback": True,
                })
                continue  # don't write
            fpath.write_text(content)

    state["edits_applied"] = edits_applied
    state["files_touched"] = sorted(files_touched)
    state["escalations"] = (state.get("escalations") or []) + escalations
    _log(state, f"apply: {edits_applied} edits across {len(files_touched)} files, "
                f"{len(escalations)} escalations")
    return state


# ─────────────────────── node 6: migrate remaining files ───────────────────────


def _migrate_session_block(content: str, email_expr: str) -> tuple[str, int]:
    """Transform Neo4j driver/session usage into FalkorDB graph.query.

    Handles two patterns:

      Pattern A (consecutive):
          driver = get_neo4j()
          with driver.session() as s:
              <body using s.run(...)>

      Pattern B (disconnected — the more common shape in this codebase):
          driver = get_neo4j()    # somewhere in the function
          ...other code...
          with driver.session() as s:   # later, possibly multiple times
              <body using s.run(...)>

    Strategy:
      1. Replace every `<indent>driver = get_neo4j()` line with
         `<indent>graph = get_student_graph(<email_expr>)`.
      2. For every `<indent>with driver.session() as <sess>:` block, remove
         the with-line and dedent its body by 4 spaces, also rewriting
         `<sess>.run(` → `graph.query(`.

    Returns (new_content, n_changes).
    """
    n = 0
    lines = content.splitlines(keepends=True)

    # Pass 1: rewrite `driver = get_neo4j()` lines
    for idx, ln in enumerate(lines):
        m = re.match(r"^(?P<ind>\s*)driver\s*=\s*get_neo4j\(\)\s*$", ln)
        if m:
            lines[idx] = f"{m.group('ind')}graph = get_student_graph({email_expr})\n"
            n += 1

    # Pass 2: find every `with driver.session() as <sess>:` and dedent its body
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        with_m = re.match(
            r"^(?P<ind>\s*)with\s+driver\.session\(\)\s+as\s+(?P<sess>\w+)\s*:\s*$",
            ln,
        )
        if with_m:
            indent = with_m.group("ind")
            sess = with_m.group("sess")
            body_indent = indent + "    "
            j = i + 1
            # Walk forward while we're inside the with-block.
            while j < len(lines):
                body_ln = lines[j]
                if body_ln.strip() == "":
                    out.append(body_ln)
                    j += 1
                    continue
                # Block continues as long as the line is at body_indent or deeper.
                if body_ln.startswith(body_indent):
                    stripped = body_ln[4:]
                    stripped = stripped.replace(f"{sess}.run(", "graph.query(")
                    out.append(stripped)
                    j += 1
                else:
                    break
            n += 1
            i = j
            continue
        out.append(ln)
        i += 1
    return "".join(out), n


def _kwargs_to_dict_in_query_calls(content: str) -> tuple[str, int]:
    """Rewrite `graph.query(QUERY, foo=1, bar=2)` → `graph.query(QUERY, {"foo": 1, "bar": 2})`.

    Done with a focused regex; only single-line call signatures are touched.
    Multi-line calls are left for manual review (returned in the escalations).
    """
    # Match graph.query("...", k=v[, k=v]*) on a single line.
    pat = re.compile(
        r'graph\.query\(\s*("[^"]*"|\'[^\']*\'|f"[^"]*"|f\'[^\']*\')\s*,\s*((?:\w+\s*=\s*[^,()]+,?\s*)+)\)'
    )
    n = 0

    def _sub(m: re.Match) -> str:
        nonlocal n
        cypher, kwargs_blob = m.group(1), m.group(2)
        # Parse "k=v, k=v" naive split — only safe for one-line cases.
        pairs = []
        for kv in re.findall(r"(\w+)\s*=\s*([^,()]+)", kwargs_blob):
            k, v = kv
            pairs.append(f'"{k}": {v.strip()}')
        n += 1
        return f"graph.query({cypher}, {{{', '.join(pairs)}}})"

    new = pat.sub(_sub, content)
    return new, n


def _ensure_get_student_graph_import(content: str) -> str:
    if "get_student_graph" in content and "from app.neo4j_driver import" in content:
        # Already imported somewhere; still try to add it to the canonical import if it isn't there.
        if re.search(r"from app\.neo4j_driver import [^\n]*\bget_student_graph\b", content):
            return content
    # If `get_neo4j` was imported, swap it
    def _swap(m: re.Match) -> str:
        names = sorted(
            set(s.strip() for s in m.group(1).split(",")) - {"get_neo4j"} | {"get_student_graph"}
        )
        return "from app.neo4j_driver import " + ", ".join(names)

    new = re.sub(r"from app\.neo4j_driver import\s+([^\n(]+)", _swap, content, count=1)
    if new != content:
        return new
    return _insert_after_imports(content, "from app.neo4j_driver import get_student_graph")


# Heuristic table: file → variable name (already in scope) that holds the student email.
# These come from a manual read of each file. If a file isn't in this map and has
# multiple plausible candidates, the node escalates rather than guessing.
EMAIL_EXPR_BY_FILE: dict[str, str] = {
    "app/api/alerts.py": "email",
    "app/api/coach.py": "email",
    "app/api/lms.py": "email",
    "app/sync/grade_sync.py": "student_email",
}


PDF_PARSER_STUB = '''def write_syllabus_to_neo4j(syllabus: ParsedSyllabus, pdf_path: str) -> None:
    """Stubbed during the Neo4j → FalkorDB migration.

    The original implementation wrote Course/Topic/Textbook nodes to a single
    global Neo4j graph. Under per-student FalkorDB isolation, this function
    needs a `student_email` parameter and a redesign of the schema (each
    student owns their own copy of LMSCourse-related nodes, with no shared
    Course/Topic catalog). It has no current callers, so the migration leaves
    it stubbed rather than guess at the new shape.
    """
    raise NotImplementedError(
        "write_syllabus_to_neo4j is disabled pending a per-student redesign. "
        "Add a `student_email: str` parameter and use `get_student_graph(email)`."
    )
'''


def n_stub_dead_pdf_parser(state: State) -> State:
    """The legacy `write_syllabus_to_neo4j` function in pdf_parser.py has no
    callers and pre-dates the per-student FalkorDB model. Replace its body
    with a stub so the import side of the module stays usable.
    """
    path = REPO / "app" / "syllabus" / "pdf_parser.py"
    if not path.exists():
        return _log(state, "pdf_parser: file missing, skipping")
    original = path.read_text()
    if "def write_syllabus_to_neo4j" not in original:
        return _log(state, "pdf_parser: stub target missing, skipping")
    try:
        tree = ast.parse(original)
    except SyntaxError as e:
        state.setdefault("escalations", []).append({
            "file": "app/syllabus/pdf_parser.py",
            "reason": f"can't parse before stub: {e}",
        })
        return _log(state, "pdf_parser: parse failed, skipping")

    # Find the FunctionDef
    func_node: ast.FunctionDef | None = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "write_syllabus_to_neo4j":
            func_node = n
            break
    if func_node is None:
        return _log(state, "pdf_parser: write_syllabus_to_neo4j not found at top level")

    # Replace the function definition (start of first decorator or `def` to end of body)
    if func_node.decorator_list:
        first_dec = func_node.decorator_list[0]
        start_line = first_dec.lineno
    else:
        start_line = func_node.lineno
    end_line = func_node.end_lineno or start_line

    lines = original.splitlines(keepends=True)
    new_content = "".join(lines[: start_line - 1]) + PDF_PARSER_STUB + "".join(lines[end_line:])

    # Also remove the get_neo4j import if it's now unused.
    if "get_neo4j" not in new_content[new_content.find("def "):]:
        new_content = re.sub(
            r"from app\.neo4j_driver import get_neo4j\s*\n", "", new_content
        )

    try:
        ast.parse(new_content)
    except SyntaxError as e:
        state.setdefault("escalations", []).append({
            "file": "app/syllabus/pdf_parser.py",
            "reason": f"post-stub parse failed: {e}",
            "rollback": True,
        })
        return _log(state, "pdf_parser: post-stub parse failed, leaving original")
    path.write_text(new_content)
    files_touched = set(state.get("files_touched") or [])
    files_touched.add("app/syllabus/pdf_parser.py")
    state["files_touched"] = sorted(files_touched)
    return _log(state, "pdf_parser: stubbed dead write_syllabus_to_neo4j function")


def n_migrate_remaining(state: State) -> State:
    escalations: list[dict] = state.get("escalations") or []
    files_touched = set(state.get("files_touched") or [])
    converted: list[str] = []
    for fpath_rel in state.get("unmigrated_files", []):
        if fpath_rel not in EMAIL_EXPR_BY_FILE:
            escalations.append({
                "file": fpath_rel,
                "reason": "no email_expr mapping — leaving for manual review",
            })
            continue
        email_expr = EMAIL_EXPR_BY_FILE[fpath_rel]
        fpath = REPO / fpath_rel
        original = fpath.read_text()
        content, n_sess = _migrate_session_block(original, email_expr)
        content, n_kw = _kwargs_to_dict_in_query_calls(content)
        if content == original:
            escalations.append({
                "file": fpath_rel,
                "reason": "migration produced no changes (pattern not matched)",
            })
            continue
        content = _ensure_get_student_graph_import(content)
        # Parse check
        try:
            ast.parse(content)
        except SyntaxError as e:
            escalations.append({
                "file": fpath_rel,
                "reason": f"post-migration parse failed: {e}",
                "rollback": True,
            })
            continue
        fpath.write_text(content)
        converted.append(fpath_rel)
        files_touched.add(fpath_rel)
        _log(state, f"migrate: {fpath_rel} — {n_sess} session blocks, {n_kw} kwarg→dict rewrites")
    state["escalations"] = escalations
    state["files_touched"] = sorted(files_touched)
    return _log(state, f"migrate: converted {len(converted)} files")


# ─────────────────────── node 6b: unify result access ───────────────────────


def _segment_for_node(content: str, node: ast.AST) -> tuple[int, int]:
    """Return (start_offset, end_offset) of `node` in `content`. Uses lineno/col_offset."""
    line_starts = [0]
    for i, ch in enumerate(content):
        if ch == "\n":
            line_starts.append(i + 1)
    start = line_starts[node.lineno - 1] + node.col_offset
    end_line = getattr(node, "end_lineno", node.lineno)
    end_col = getattr(node, "end_col_offset", None)
    if end_col is None:
        return start, len(content)
    end = line_starts[end_line - 1] + end_col
    return start, end


def _ast_call_is(node: ast.AST, names: tuple[str, ...]) -> bool:
    return (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in names)


def _ast_query_call(value: ast.AST) -> ast.Call | None:
    """If `value` is a call to `<X>.query(...)`, return the Call node; else None."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
            and value.func.attr == "query":
        return value
    return None


def _rewrite_query_assignments(content: str) -> tuple[str, int]:
    """Rewrite canonical query-result shapes so the resulting variable holds a
    dict / list-of-dicts. AST-based — paren-safe across multi-line cypher.

    Patterns rewritten:
      var = X.query(...).result_set                → var = rows_to_dicts(X.query(...))
      var = list(X.query(...))                     → var = rows_to_dicts(X.query(...))
      var = list(X.query(...).result_set)          → var = rows_to_dicts(X.query(...))
      var = R.result_set[0] if R.result_set else None  → var = first_dict(R)
      var = X.query(...).single()                  → var = first_dict(X.query(...))
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0

    edits: list[tuple[int, int, str]] = []  # (start, end, replacement) sorted later

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        var_start, _ = _segment_for_node(content, node.targets[0])
        rhs_start, rhs_end = _segment_for_node(content, node.value)
        rhs_segment = content[rhs_start:rhs_end]

        # Pattern 1: X.query(...).result_set
        v = node.value
        if isinstance(v, ast.Attribute) and v.attr == "result_set":
            inner = v.value
            if _ast_query_call(inner) is not None:
                qc_start, qc_end = _segment_for_node(content, inner)
                edits.append((rhs_start, rhs_end, f"rows_to_dicts({content[qc_start:qc_end]})"))
                continue

        # Pattern 2: list(X.query(...))   or   list(X.query(...).result_set)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "list" \
                and len(v.args) == 1:
            inner = v.args[0]
            inner_call: ast.Call | None = _ast_query_call(inner)
            if inner_call is None and isinstance(inner, ast.Attribute) \
                    and inner.attr == "result_set":
                inner_call = _ast_query_call(inner.value)
            if inner_call is not None:
                qc_start, qc_end = _segment_for_node(content, inner_call)
                edits.append((rhs_start, rhs_end, f"rows_to_dicts({content[qc_start:qc_end]})"))
                continue

        # Pattern 3: R.result_set[0] if R.result_set else None
        if isinstance(v, ast.IfExp):
            body, test, orelse = v.body, v.test, v.orelse
            # body: <R>.result_set[0]
            # test: <R>.result_set
            # orelse: None
            ok_body = (isinstance(body, ast.Subscript)
                       and isinstance(body.value, ast.Attribute)
                       and body.value.attr == "result_set"
                       and isinstance(body.slice, ast.Constant) and body.slice.value == 0)
            ok_test = (isinstance(test, ast.Attribute) and test.attr == "result_set")
            ok_orelse = isinstance(orelse, ast.Constant) and orelse.value is None
            if ok_body and ok_test and ok_orelse:
                r_node = body.value.value  # R in R.result_set[0]
                r_start, r_end = _segment_for_node(content, r_node)
                edits.append((rhs_start, rhs_end, f"first_dict({content[r_start:r_end]})"))
                continue

        # Pattern 4: X.query(...).single()
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) \
                and v.func.attr == "single" and not v.args:
            inner = v.func.value
            qc = _ast_query_call(inner)
            if qc is not None:
                qc_start, qc_end = _segment_for_node(content, qc)
                edits.append((rhs_start, rhs_end, f"first_dict({content[qc_start:qc_end]})"))
                continue

    if not edits:
        return content, 0

    # Apply edits in reverse so offsets remain valid.
    edits.sort(key=lambda e: -e[0])
    new = content
    for start, end, replacement in edits:
        new = new[:start] + replacement + new[end:]

    return new, len(edits)


def _unwrap_params_anti_pattern(content: str) -> tuple[str, int]:
    """Rewrite `<X>.query(QUERY, {"params": {...inner...}})` → `<X>.query(QUERY, {...inner...})`.

    A leftover from an earlier Qwen run that assumed Cypher drivers want a
    `{"params": {...}}` envelope. FalkorDB takes the parameters dict directly.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "query"):
            continue
        if len(node.args) < 2:
            continue
        params_arg = node.args[1]
        if not isinstance(params_arg, ast.Dict):
            continue
        # Must be a one-key dict {"params": <inner_dict>}
        if len(params_arg.keys) != 1:
            continue
        k = params_arg.keys[0]
        if not (isinstance(k, ast.Constant) and k.value == "params"):
            continue
        inner = params_arg.values[0]
        if not isinstance(inner, ast.Dict):
            continue
        in_start, in_end = _segment_for_node(content, inner)
        wrap_start, wrap_end = _segment_for_node(content, params_arg)
        edits.append((wrap_start, wrap_end, content[in_start:in_end]))

    if not edits:
        return content, 0
    edits.sort(key=lambda e: -e[0])
    new = content
    for start, end, replacement in edits:
        new = new[:start] + replacement + new[end:]
    return new, len(edits)


def _rewrite_query_kwargs_to_dict(content: str) -> tuple[str, int]:
    """Rewrite `<X>.query(QUERY, key=val, key2=val2)` → `<X>.query(QUERY, {"key": val, "key2": val2})`.

    FalkorDB's `graph.query()` takes the cypher string + a single positional dict
    of parameters. Neo4j's `session.run()` accepted kwargs. The Qwen sweep that
    swapped `s.run(` → `graph.query(` left the kwargs unchanged, producing
    TypeErrors at runtime.

    AST-based so multi-line calls and nested parens work safely.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0
    edits: list[tuple[int, int, str]] = []

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "query"
                and node.keywords):
            continue
        # Don't touch if there's already a dict positional after the cypher.
        if len(node.args) >= 2:
            # If second positional is a Dict literal, the caller already passed
            # parameters as a dict and we'd be doubling. Skip.
            continue
        if not node.args:
            continue
        cypher_arg = node.args[0]
        cypher_start, cypher_end = _segment_for_node(content, cypher_arg)
        cypher_src = content[cypher_start:cypher_end]
        # Build the dict literal preserving source for each value.
        pairs: list[str] = []
        for kw in node.keywords:
            if kw.arg is None:
                # **kwargs splat — wrap the value as-is.
                v_start, v_end = _segment_for_node(content, kw.value)
                pairs.append(f"**{content[v_start:v_end]}")
            else:
                v_start, v_end = _segment_for_node(content, kw.value)
                pairs.append(f'"{kw.arg}": {content[v_start:v_end]}')
        dict_src = "{" + ", ".join(pairs) + "}"
        # Now rewrite the entire call: <X>.query(<cypher_src>, <dict_src>)
        # We rewrite ONLY the kwargs span — between the comma after cypher_arg
        # and the closing paren of the call.
        call_start, call_end = _segment_for_node(content, node)
        # Build a fresh call body
        # Receiver dot expr
        func_attr = node.func  # ast.Attribute
        recv_start, recv_end = _segment_for_node(content, func_attr.value)
        receiver = content[recv_start:recv_end]
        new_call = f"{receiver}.query({cypher_src}, {dict_src})"
        edits.append((call_start, call_end, new_call))

    if not edits:
        return content, 0
    edits.sort(key=lambda e: -e[0])
    new = content
    for start, end, replacement in edits:
        new = new[:start] + replacement + new[end:]
    return new, len(edits)


def _rewrite_dot_single(content: str) -> tuple[str, int]:
    """Rewrite inline `<expr>.single()` calls (with no args) to `first_dict(<expr>)`.

    Catches patterns like:
        result.single()["cnt"]      → first_dict(result)["cnt"]
        if res.single(): ...        → if first_dict(res): ...
        result.single()             → first_dict(result)

    Skips `<expr>.single()` when `<expr>` itself is a `Call` to one of our
    helper names — defensive against accidental double-wrap.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0

    HELPER_NAMES = {"first_dict", "rows_to_dicts", "node_props"}
    edits: list[tuple[int, int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "single"
                and not node.args and not node.keywords):
            continue
        receiver = node.func.value
        # Skip if receiver is already a helper call
        if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) \
                and receiver.func.id in HELPER_NAMES:
            continue
        call_start, call_end = _segment_for_node(content, node)
        recv_start, recv_end = _segment_for_node(content, receiver)
        edits.append((call_start, call_end, f"first_dict({content[recv_start:recv_end]})"))

    if not edits:
        return content, 0
    edits.sort(key=lambda e: -e[0])
    new = content
    for start, end, replacement in edits:
        new = new[:start] + replacement + new[end:]
    return new, len(edits)


def _rewrite_dict_for_in_query(content: str) -> tuple[str, int]:
    """Rewrite list/set comprehensions of the form:
        [dict(r) for r in <X>.query(...)]
        [dict(r) for r in <X>.query(...).result_set]
      → rows_to_dicts(<X>.query(...))

    AST-based, paren-safe.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0

    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ListComp):
            continue
        if len(node.generators) != 1:
            continue
        gen = node.generators[0]
        # elt must be `dict(<name>)` where <name> matches gen.target
        elt = node.elt
        if not (isinstance(elt, ast.Call) and isinstance(elt.func, ast.Name)
                and elt.func.id == "dict" and len(elt.args) == 1
                and isinstance(elt.args[0], ast.Name)
                and isinstance(gen.target, ast.Name)
                and elt.args[0].id == gen.target.id):
            continue
        iter_node = gen.iter
        # Allow `X.query(...)` or `X.query(...).result_set`
        inner_call: ast.Call | None = _ast_query_call(iter_node)
        if inner_call is None and isinstance(iter_node, ast.Attribute) \
                and iter_node.attr == "result_set":
            inner_call = _ast_query_call(iter_node.value)
        if inner_call is None:
            continue
        qc_start, qc_end = _segment_for_node(content, inner_call)
        comp_start, comp_end = _segment_for_node(content, node)
        edits.append((comp_start, comp_end, f"rows_to_dicts({content[qc_start:qc_end]})"))

    if not edits:
        return content, 0
    edits.sort(key=lambda e: -e[0])
    new = content
    for start, end, replacement in edits:
        new = new[:start] + replacement + new[end:]
    return new, len(edits)


def _strip_redundant_wraps(content: str) -> tuple[str, int]:
    """Remove redundant `first_dict(X)` / `rows_to_dicts(X)` / `dict(X)` calls
    where `X` was already assigned the same helper's output earlier in scope.

    This catches the post-unify pattern:
        rec = first_dict(graph.query(QUERY))
        ...
        return {"item": first_dict(rec)}    ← rec is already a dict; remove the wrap
    """
    n = 0
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, 0
    lines = content.splitlines()

    # Build a map: variable name → kind of helper used in its (most recent) assignment
    # Scope tracking would be ideal, but we use a flat top-down walk and rely on
    # the rewrite being syntactically safe (we only remove a wrap if the var
    # is currently known as already-helper-wrapped).
    assigned_helper: dict[str, str] = {}

    class Walker(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                kind = self._helper_kind(node.value)
                if kind:
                    assigned_helper[name] = kind
            self.generic_visit(node)

        @staticmethod
        def _helper_kind(value: ast.AST) -> str | None:
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                if value.func.id in ("first_dict", "rows_to_dicts", "node_props"):
                    return value.func.id
            # Subscript: `rows_to_dicts(...)[0]` → no longer a helper output
            return None

    Walker().visit(tree)

    # Now find all `first_dict(IDENT)` / `dict(IDENT)` / `rows_to_dicts(IDENT)`
    # calls where IDENT is in assigned_helper. We do this with regexes line by
    # line — safe because we only target a fixed set of call shapes.
    for ident, kind in assigned_helper.items():
        # `first_dict(IDENT)` when IDENT is first_dict(...) → just IDENT
        pat = re.compile(rf"\bfirst_dict\(\s*{re.escape(ident)}\s*\)")
        new_content = pat.sub(ident, "\n".join(lines))
        diffs = lines and (new_content != "\n".join(lines))
        if diffs:
            lines = new_content.splitlines()
            n += 1
        # `dict(IDENT)` when IDENT is rows_to_dicts(...) → IDENT (it's already a list of dicts)
        # but only inside `{**dict(IDENT), ...}` or `dict(IDENT) for IDENT in ...` patterns; skip
        # since `dict(somedict)` is valid and equivalent. Leaves them alone for clarity.

    return ("\n".join(lines) + ("\n" if content.endswith("\n") else "")), n


def n_unify_result_access(state: State) -> State:
    files_touched = set(state.get("files_touched") or [])
    escalations = state.get("escalations") or []
    total_rewrites = 0
    for p in APP_DIR.rglob("*.py"):
        rel = p.relative_to(REPO).as_posix()
        if rel in IGNORE_UNMIGRATED or rel.endswith("falkordb_helpers.py"):
            continue
        original = p.read_text()
        if ".query(" not in original and ".result_set" not in original and ".single()" not in original:
            continue
        rewritten, n = _rewrite_query_assignments(original)
        rewritten, n_unwrap = _unwrap_params_anti_pattern(rewritten)
        rewritten, n_kw = _rewrite_query_kwargs_to_dict(rewritten)
        rewritten, n_comp = _rewrite_dict_for_in_query(rewritten)
        rewritten, n_single = _rewrite_dot_single(rewritten)
        rewritten, n_wraps = _strip_redundant_wraps(rewritten)
        n += n_unwrap + n_kw + n_comp + n_single
        if (n + n_wraps) == 0 or rewritten == original:
            continue
        rewritten = _ensure_helper_import(rewritten)
        try:
            ast.parse(rewritten)
        except SyntaxError as e:
            escalations.append({
                "file": rel, "reason": f"unify_result_access parse failed: {e}",
                "rollback": True,
            })
            continue
        p.write_text(rewritten)
        files_touched.add(rel)
        total_rewrites += n
    state["files_touched"] = sorted(files_touched)
    state["escalations"] = escalations
    return _log(state, f"unify: {total_rewrites} query-assignment rewrites")


# ─────────────────────── node 7: verify ───────────────────────


def _exported_names(module_source: str) -> set[str]:
    """Top-level names a module exports (functions, classes, module-level assignments)."""
    try:
        tree = ast.parse(module_source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _scan_dangling_imports(repo_root: Path) -> list[dict]:
    """Find `from <internal_module> import <NAME>` where NAME doesn't exist in
    the target module. This catches symbols that were removed during the
    migration (e.g. `neo4j_driver` removed from app/neo4j_driver.py).
    """
    # Only check intra-repo (app.*) imports.
    module_cache: dict[str, set[str]] = {}

    def names_for(modpath: str) -> set[str] | None:
        if modpath in module_cache:
            return module_cache[modpath]
        # Try app/foo/bar.py and app/foo/bar/__init__.py
        rel = modpath.replace(".", "/")
        candidates = [repo_root / f"{rel}.py", repo_root / rel / "__init__.py"]
        for c in candidates:
            if c.exists():
                module_cache[modpath] = _exported_names(c.read_text())
                return module_cache[modpath]
        return None

    dangling: list[dict] = []
    for p in (repo_root / "app").rglob("*.py"):
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            if not mod.startswith("app."):
                continue
            exports = names_for(mod)
            if exports is None:
                continue  # can't resolve module; skip
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name not in exports:
                    dangling.append({
                        "file": p.relative_to(repo_root).as_posix(),
                        "line": node.lineno,
                        "module": mod,
                        "missing": alias.name,
                    })
    return dangling


def n_verify(state: State) -> State:
    parse_failures: list[dict] = []
    for p in APP_DIR.rglob("*.py"):
        try:
            ast.parse(p.read_text())
        except SyntaxError as e:
            parse_failures.append({"file": p.relative_to(REPO).as_posix(), "error": str(e)})

    dangling = _scan_dangling_imports(REPO)
    state["dangling_imports"] = dangling

    leftover_unmig = [
        ln.split(":", 1)[0]
        for ln in _grep(r"get_neo4j\(\)|driver\.session\(")
    ]
    leftover_unmig = sorted({u for u in leftover_unmig if u not in IGNORE_UNMIGRATED})

    # Any remaining `dict(IDENT)` or `dict(IDENT[N])` outside our skip list?
    # Use DICT_CALL_RE (with lookbehind) to avoid false positives inside
    # `first_dict(`, `defaultdict(`, etc.
    raw = _grep(r"dict\(\s*[a-zA-Z_][a-zA-Z0-9_]*(\s*\[\s*[0-9]+\s*\])?\s*\)")
    skip = (
        "dict(zip", "dict(self.", "dict(props", "dict(asyncio",
        "dict(json", "dict(payload", "dict(parsed", "dict(config", "dict(item",
    )
    leftover_dict: list[dict] = []
    for line in raw:
        try:
            fpath, lineno, content = line.split(":", 2)
        except ValueError:
            continue
        if not DICT_CALL_RE.search(content):
            continue
        if any(s in content for s in skip):
            continue
        if fpath == "app/scripts/migrate_neo4j_to_falkordb.py":
            continue
        if fpath.endswith("falkordb_helpers.py"):
            continue
        leftover_dict.append({"file": fpath, "line": int(lineno), "content": content.strip()})

    state["parse_failures"] = parse_failures
    state["leftover_unmigrated"] = leftover_unmig
    state["leftover_dict_node"] = leftover_dict
    return _log(state, f"verify: {len(parse_failures)} parse failures, "
                       f"{len(leftover_unmig)} unmigrated files left, "
                       f"{len(leftover_dict)} dict() sites left, "
                       f"{len(dangling)} dangling imports")


# ─────────────────────── node 8: report ───────────────────────


def n_report(state: State) -> State:
    print("\n" + "=" * 64)
    print("RECOVERY GRAPH REPORT")
    print("=" * 64)
    print(f"edits applied:        {state.get('edits_applied', 0)}")
    print(f"files touched:        {len(state.get('files_touched') or [])}")
    for f in state.get("files_touched") or []:
        print(f"  - {f}")
    print(f"parse failures:       {len(state.get('parse_failures') or [])}")
    for p in state.get("parse_failures") or []:
        print(f"  - {p['file']}: {p['error']}")
    print(f"leftover unmigrated:  {len(state.get('leftover_unmigrated') or [])}")
    for f in state.get("leftover_unmigrated") or []:
        print(f"  - {f}")
    print(f"leftover dict sites:  {len(state.get('leftover_dict_node') or [])}")
    for d in (state.get("leftover_dict_node") or [])[:25]:
        print(f"  - {d['file']}:{d['line']}  {d['content'][:90]}")
    if len(state.get("leftover_dict_node") or []) > 25:
        print(f"  ... and {len(state['leftover_dict_node']) - 25} more")
    print(f"dangling imports:     {len(state.get('dangling_imports') or [])}")
    for d in (state.get("dangling_imports") or [])[:15]:
        print(f"  - {d['file']}:{d['line']}  from {d['module']} import {d['missing']}")
    if len(state.get("dangling_imports") or []) > 15:
        print(f"  ... and {len(state['dangling_imports']) - 15} more")
    print(f"escalations:          {len(state.get('escalations') or [])}")
    for e in (state.get("escalations") or [])[:25]:
        f = e.get("file", "?")
        ln = e.get("line", "?")
        print(f"  - {f}:{ln}  {e.get('reason', e.get('verdict', '?'))}")
    if len(state.get("escalations") or []) > 25:
        print(f"  ... and {len(state['escalations']) - 25} more")
    print(f"errors:               {len(state.get('errors') or [])}")
    for e in state.get("errors") or []:
        print(f"  - {e}")
    print("=" * 64)
    return state


# ─────────────────────── graph wiring ───────────────────────


def build_graph():
    g = StateGraph(State)
    g.add_node("pin_requirement", n_pin_requirement)
    g.add_node("write_helpers", n_write_helpers)
    g.add_node("scan", n_scan_codebase)
    g.add_node("classify", n_classify)
    g.add_node("apply_dict_fixes", n_apply_dict_fixes)
    g.add_node("migrate_remaining", n_migrate_remaining)
    g.add_node("stub_dead_pdf_parser", n_stub_dead_pdf_parser)
    g.add_node("unify_result_access", n_unify_result_access)
    g.add_node("verify", n_verify)
    g.add_node("report", n_report)

    g.add_edge(START, "pin_requirement")
    g.add_edge("pin_requirement", "write_helpers")
    g.add_edge("write_helpers", "scan")
    g.add_edge("scan", "classify")
    g.add_edge("classify", "apply_dict_fixes")
    g.add_edge("apply_dict_fixes", "migrate_remaining")
    g.add_edge("migrate_remaining", "stub_dead_pdf_parser")
    # unify_result_access runs LAST among edits so any newly-migrated
    # `graph.query(...).result_set` assignments get rewritten too.
    g.add_edge("stub_dead_pdf_parser", "unify_result_access")
    g.add_edge("unify_result_access", "verify")
    g.add_edge("verify", "report")
    g.add_edge("report", END)
    return g.compile()


def main():
    graph = build_graph()
    final = graph.invoke({})
    # Non-zero exit if anything's still broken
    if (final.get("parse_failures") or final.get("errors")
            or final.get("leftover_unmigrated")
            or final.get("leftover_dict_node")):
        sys.exit(1)


if __name__ == "__main__":
    main()
