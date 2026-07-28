"""Template library for the canonical engineering graph.

A template is a function that takes a `parameters` dict and returns a
`TemplateResult` dict. The canonical execution node walks the plan's phases
and dispatches each to its named template. Templates are deliberately small
and composable — `parallel_fanout` can itself dispatch sub-templates.

Adding a new template:
    1. Implement `template_<name>(parameters: dict) -> TemplateResult`
    2. Register it in REGISTRY
    3. Document its parameters schema in the docstring

Keep templates side-effect-free except for the work they're meant to do:
    - LanceDB reads ok
    - Qwen calls ok
    - Voyage calls ok
    - Filesystem writes only via explicit `outputs.write` channels
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypedDict

import lancedb

import qwen_client
import voyage_embedder

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
DEFAULT_TABLES = ["project_files", "memories"]


class Citation(TypedDict, total=False):
    table: str
    id: str
    workspace: str
    rel_path: str
    score: float
    excerpt: str


class TemplateResult(TypedDict, total=False):
    output: dict
    citations: list[Citation]
    log: list[str]
    tokens: dict


# ─────────────────────── helpers ───────────────────────

def _now() -> float:
    return time.time()


def _excerpt(text: str, n: int = 200) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    return text[:n] + "…"


def _search(table_name: str, query_vec: list[float], k: int,
            where: str | None = None) -> list[dict]:
    db = lancedb.connect(URI)
    t = db.open_table(table_name)
    q = t.search(query_vec).metric("cosine").limit(k)
    if where:
        q = q.where(where, prefilter=True)
    return q.to_list()


# ─────────────────────── retrieve_then_answer ───────────────────────

def template_retrieve_then_answer(parameters: dict) -> TemplateResult:
    """RAG QA: embed question → search → ground answer in retrieved chunks.

    parameters:
      question (str, required)
      top_k (int, default 8) — chunks per table
      tables (list[str], default ['project_files','memories'])
      workspaces (list[str], optional) — restrict to these workspaces
      max_tokens (int, default 800)
      system (str, optional) — system prompt override

    Output:
      { "answer": str }
    """
    question = parameters["question"]
    top_k = int(parameters.get("top_k", 8))
    tables = parameters.get("tables") or DEFAULT_TABLES
    workspaces = parameters.get("workspaces")
    max_tokens = int(parameters.get("max_tokens", 800))

    log: list[str] = []
    t0 = _now()

    # 1. Embed query
    embedder = voyage_embedder.get()
    qvec = embedder.embed([question], input_type="query")[0]
    log.append(f"embedded query in {_now()-t0:.2f}s (dim={len(qvec)})")

    # 2. Search each table
    hits: list[dict] = []
    citations: list[Citation] = []
    where_clause = None
    if workspaces:
        ws_list = ", ".join(f"'{w}'" for w in workspaces)
        where_clause = f"workspace IN ({ws_list})"

    for tname in tables:
        t1 = _now()
        # `where` only applies if the table has a workspace column.
        clause = where_clause if tname in ("project_files", "memories") else None
        rows = _search(tname, qvec, top_k, where=clause)
        log.append(f"searched {tname}: {len(rows)} hits in {_now()-t1:.2f}s")
        for r in rows:
            text = r.get("text") or r.get("content") or r.get("summary") or ""
            cite: Citation = {
                "table": tname,
                "id": r.get("id", ""),
                "workspace": r.get("workspace", ""),
                "rel_path": r.get("rel_path") or r.get("name") or "",
                "score": float(r.get("_distance", 0.0)),
                "excerpt": _excerpt(text, 240),
            }
            citations.append(cite)
            hits.append({"table": tname, "text": text, **cite})

    # 3. Build a grounded prompt
    system_prompt = parameters.get("system") or (
        "You are a careful engineering assistant grounded in the user's own "
        "codebase and memory store. Answer the question using ONLY the "
        "provided context chunks. If the chunks do not contain the answer, "
        "say so explicitly. Cite chunks inline using the bracketed [n] "
        "notation that matches their order below."
    )
    ctx_blocks: list[str] = []
    for i, h in enumerate(hits, start=1):
        loc = f"{h['table']}:{h['workspace']}/{h['rel_path']}".strip("/")
        ctx_blocks.append(f"[{i}] ({loc})\n{h['text']}")
    user_prompt = (
        f"Question: {question}\n\n"
        f"Context chunks (each numbered for citation):\n\n"
        + "\n\n---\n\n".join(ctx_blocks)
    )

    # 4. Generate the answer
    t2 = _now()
    qc = qwen_client.get()
    answer = qc.text(
        prompt=user_prompt,
        system=system_prompt,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    log.append(f"qwen generated in {_now()-t2:.2f}s ({qc.completion_tokens} comp tokens cumulative)")

    return {
        "output": {"answer": answer, "n_chunks": len(hits)},
        "citations": citations,
        "log": log,
        "tokens": qc.stats(),
    }


# ─────────────────────── parallel_fanout (stub for v1) ───────────────────────

def template_parallel_fanout(parameters: dict) -> TemplateResult:
    """Fan out a sub-template across a list of items, concurrently.

    parameters:
      items (list[dict], required) — each item becomes one sub-invocation
      subtemplate (str, required) — template name to invoke per item
      subparameters_template (dict, required) — sub-template parameters,
        with `{item.<field>}` placeholders substituted from each item
      max_workers (int, default 4)

    Output:
      { "results": list[dict], "errors": list[dict] }
    """
    items = parameters["items"]
    subname = parameters["subtemplate"]
    subparams_t = parameters["subparameters_template"]
    max_workers = int(parameters.get("max_workers", 4))

    def _substitute(t: Any, item: dict) -> Any:
        if isinstance(t, str):
            try:
                return t.format(item=type("I", (), item))
            except Exception:
                return t
        if isinstance(t, dict):
            return {k: _substitute(v, item) for k, v in t.items()}
        if isinstance(t, list):
            return [_substitute(v, item) for v in t]
        return t

    log: list[str] = []
    citations: list[Citation] = []
    results: list[dict] = []
    errors: list[dict] = []

    sub_fn = REGISTRY[subname]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(sub_fn, _substitute(subparams_t, item)): item
            for item in items
        }
        for fut in concurrent.futures.as_completed(futs):
            item = futs[fut]
            try:
                r = fut.result()
                results.append({"item": item, **r.get("output", {})})
                citations.extend(r.get("citations", []))
                log.extend([f"[item={item}] {l}" for l in r.get("log", [])])
            except Exception as e:
                errors.append({"item": item, "error": f"{type(e).__name__}: {e}"})

    return {
        "output": {"results": results, "errors": errors},
        "citations": citations,
        "log": log,
        "tokens": qwen_client.get().stats(),
    }


# ─────────────────────── code_change_proposal ───────────────────────

_PROPOSAL_SYSTEM = """You are a precise code-changing assistant. Given a change spec, the current contents of target files, and reference patterns from sister projects, produce a JSON response with EXACTLY this shape:

{
  "files": [
    {"path": "<absolute path>", "new_content": "<complete new file contents>", "rationale": "<one sentence why>"}
  ],
  "verify": {"kind": "python_compile|tsc|pytest|shell", "command": "<shell command to run>", "expect": "<expected behaviour, e.g. exit 0>"},
  "notes": "<any caveats or follow-up items>"
}

Rules:
- Output VALID JSON only — no markdown fences around the outer object.
- Every target file must appear in `files`, even if unchanged (set new_content to the current content).
- `new_content` is the COMPLETE new file content, not a diff.
- Pick a `verify` command that genuinely exercises the change (python -m py_compile <file> for Python imports; tsc --noEmit for TS; a specific pytest test).
- Keep `rationale` brief and concrete.
- Do not invent paths — only use paths from the target_files list.
"""


def _parse_json_lenient(raw: str) -> dict | None:
    """Try several strategies to extract a JSON object from Qwen's output."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # Greedy match for the outermost {...}
    m = re.search(r"(\{.*\})", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


def template_code_change_proposal(parameters: dict) -> TemplateResult:
    """Propose concrete file edits to satisfy a change spec, grounded in
    indexed references from sister projects.

    parameters:
        change_spec (str, required)
        target_files (list[str], required) — absolute paths to read + propose changes for
        reference_workspaces (list[str], optional)
        reference_question (str, optional) — defaults to change_spec
        top_k (int, default 10)
        max_tokens (int, default 4000)

    Output (from Qwen, JSON-parsed):
        {"files": [{path, new_content, rationale}], "verify": {kind, command, expect}, "notes": str}
    """
    change_spec = parameters["change_spec"]
    target_files = parameters["target_files"]
    ref_workspaces = parameters.get("reference_workspaces") or []
    ref_question = parameters.get("reference_question") or change_spec
    top_k = int(parameters.get("top_k", 10))
    max_tokens = int(parameters.get("max_tokens", 4000))

    log: list[str] = []
    citations: list[Citation] = []
    t0 = _now()

    # 1. Read target files
    file_blocks: list[str] = []
    for fp in target_files:
        p = Path(fp)
        if p.exists():
            try:
                content = p.read_text()
                file_blocks.append(f"### CURRENT FILE: {fp}\n```\n{content}\n```")
                log.append(f"read target: {fp} ({len(content)} chars)")
            except Exception as e:
                file_blocks.append(f"### CURRENT FILE: {fp}\n[read error: {e}]")
                log.append(f"read error on {fp}: {e}")
        else:
            file_blocks.append(f"### TARGET FILE (TO CREATE): {fp}\n[does not exist — propose creation]")
            log.append(f"target missing (will create): {fp}")

    # 2. Retrieve grounding chunks
    ref_blocks: list[str] = []
    if ref_workspaces:
        qvec = voyage_embedder.get().embed([ref_question], input_type="query")[0]
        ws_list = ", ".join(f"'{w}'" for w in ref_workspaces)
        rows = _search("project_files", qvec, top_k, where=f"workspace IN ({ws_list})")
        for r in rows:
            text = r.get("text") or ""
            loc = f"{r.get('workspace')}/{r.get('rel_path', '')}"
            ref_blocks.append(f"### REFERENCE: {loc}\n```\n{text}\n```")
            citations.append({
                "table": "project_files",
                "id": r.get("id", ""),
                "workspace": r.get("workspace", ""),
                "rel_path": r.get("rel_path", ""),
                "score": float(r.get("_distance", 0.0)),
                "excerpt": _excerpt(text, 200),
            })
        log.append(f"retrieved {len(rows)} reference chunks")

    user_prompt_parts = [f"## Change spec\n{change_spec}", "## Target files (current)\n" + "\n\n".join(file_blocks)]
    if ref_blocks:
        user_prompt_parts.append("## Reference patterns (read-only, for grounding)\n" + "\n\n".join(ref_blocks))
    user_prompt_parts.append("Produce the JSON now.")
    user_prompt = "\n\n".join(user_prompt_parts)

    # 3. Call Qwen with JSON-mode response
    qc = qwen_client.get()
    raw = qc.text(
        prompt=user_prompt,
        system=_PROPOSAL_SYSTEM,
        max_tokens=max_tokens,
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    log.append(f"qwen returned {len(raw)} chars in {_now()-t0:.1f}s")

    parsed = _parse_json_lenient(raw)
    if parsed is None:
        log.append("ERROR: could not parse JSON from qwen output")
        return {
            "output": {"files": [], "verify": {}, "notes": "JSON parse failure", "raw_head": raw[:800]},
            "citations": citations,
            "log": log,
            "tokens": qc.stats(),
        }

    return {
        "output": parsed,
        "citations": citations,
        "log": log,
        "tokens": qc.stats(),
    }


# ─────────────────────── mechanical_text_edit ───────────────────────

def template_mechanical_text_edit(parameters: dict) -> TemplateResult:
    """Deterministic, LLM-free edits to a single file. Use when the change is
    small and locatable by exact anchor text — avoids Qwen rewriting whole
    comment-heavy files and introducing typos.

    parameters:
        target_file (str, required) — absolute path
        edits (list[dict], required) — applied IN ORDER, each is one of:
            {kind: 'replace',      find: '<exact text>', replace: '<new text>'}
            {kind: 'insert_after',  anchor: '<exact text>', content: '<new text>'}
            {kind: 'insert_before', anchor: '<exact text>', content: '<new text>'}
            {kind: 'append',        content: '<text>'}
        verify (dict, optional) — verify recipe to use
        dry_run (bool, default False)
        verify_timeout (int, default 60)
        working_dir (str, optional)

    Each edit must find its anchor exactly. Multiple matches abort the edit
    (ambiguous anchors are user error). Missing matches abort the edit. The
    template short-circuits on the first failed edit and rolls back.
    """
    target_file = parameters["target_file"]
    edits = list(parameters.get("edits") or [])
    log: list[str] = []

    path = Path(target_file)
    if not path.exists():
        return {
            "output": {"files": [], "verify": {}, "applied": False,
                       "error": f"target_file not found: {target_file}"},
            "citations": [], "log": [f"target_file missing: {target_file}"], "tokens": {},
        }

    original = path.read_text()
    content = original

    for i, edit in enumerate(edits):
        kind = edit.get("kind")
        if kind == "replace":
            find, replace = edit["find"], edit["replace"]
            n = content.count(find)
            if n == 0:
                log.append(f"edit[{i}] replace: anchor not found")
                return {
                    "output": {"applied": False, "error": f"replace anchor not found in edit[{i}]",
                               "preview": find[:120]},
                    "citations": [], "log": log, "tokens": {},
                }
            if n > 1:
                log.append(f"edit[{i}] replace: anchor matched {n} times (ambiguous)")
                return {
                    "output": {"applied": False, "error": f"replace anchor ambiguous ({n} matches) in edit[{i}]"},
                    "citations": [], "log": log, "tokens": {},
                }
            content = content.replace(find, replace, 1)
            log.append(f"edit[{i}] replace: applied")
        elif kind in ("insert_after", "insert_before"):
            anchor = edit["anchor"]
            insert = edit["content"]
            n = content.count(anchor)
            if n != 1:
                log.append(f"edit[{i}] {kind}: anchor matches {n} times (need exactly 1)")
                return {
                    "output": {"applied": False, "error": f"{kind} anchor not unique in edit[{i}]"},
                    "citations": [], "log": log, "tokens": {},
                }
            idx = content.index(anchor)
            if kind == "insert_after":
                cut = idx + len(anchor)
                content = content[:cut] + insert + content[cut:]
            else:
                content = content[:idx] + insert + content[idx:]
            log.append(f"edit[{i}] {kind}: applied")
        elif kind == "append":
            content = content + edit["content"]
            log.append(f"edit[{i}] append: applied")
        else:
            return {
                "output": {"applied": False, "error": f"unknown edit kind: {kind!r}"},
                "citations": [], "log": log, "tokens": {},
            }

    if content == original:
        return {
            "output": {"applied": False, "error": "no-op: content unchanged"},
            "citations": [], "log": log + ["no-op"], "tokens": {},
        }

    proposal = {
        "files": [{
            "path": target_file,
            "new_content": content,
            "rationale": f"mechanical edits ({len(edits)} steps)",
        }],
        "verify": parameters.get("verify") or {"kind": "none", "command": "", "expect": ""},
    }
    apply_r = template_apply_diff_and_verify({
        "proposal": proposal,
        "dry_run": parameters.get("dry_run", False),
        "verify_timeout": parameters.get("verify_timeout", 60),
        "working_dir": parameters.get("working_dir"),
    })
    return {
        "output": {
            "applied": True,
            "apply": apply_r["output"],
            "verify_passed": apply_r["output"].get("verify_result", {}).get("passed", True),
        },
        "citations": [],
        "log": log + apply_r.get("log", []),
        "tokens": {},
    }


# ─────────────────────── apply_diff_and_verify ───────────────────────

VERIFY_KINDS = {"python_compile", "tsc", "pytest", "shell"}


def template_apply_diff_and_verify(parameters: dict) -> TemplateResult:
    """Apply a code_change_proposal to disk and run its verify recipe.
    Rolls files back on verify failure.

    parameters:
        proposal (dict, required) — must contain `files` and `verify`
        dry_run (bool, default False)
        verify_timeout (int, default 90)
        working_dir (str, optional) — cwd for the verify subprocess
        backups_dir (str, optional) — defaults to ~/.claude/cache/hivemind-apply-backups/<utc>
    """
    proposal = parameters["proposal"]
    dry_run = bool(parameters.get("dry_run", False))
    verify_timeout = int(parameters.get("verify_timeout", 90))
    working_dir = parameters.get("working_dir")

    files = proposal.get("files") or []
    verify = proposal.get("verify") or {}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bk_root = parameters.get("backups_dir") or str(
        Path.home() / ".claude" / "cache" / "hivemind-apply-backups" / stamp
    )
    bk_dir = Path(bk_root)
    bk_dir.mkdir(parents=True, exist_ok=True)

    log: list[str] = []
    backups: dict[str, str] = {}
    applied: list[str] = []

    # 1. Write files (with backups of pre-existing)
    try:
        for f in files:
            if "path" not in f or "new_content" not in f:
                raise ValueError(f"file entry missing path/new_content: {f}")
            path = Path(f["path"])
            if path.exists():
                # Mirror the directory structure inside backups so collisions don't happen.
                bk_path = bk_dir / path.relative_to(path.anchor)
                bk_path.parent.mkdir(parents=True, exist_ok=True)
                bk_path.write_bytes(path.read_bytes())
                backups[str(path)] = str(bk_path)
            if not dry_run:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f["new_content"])
            applied.append(str(path))
            log.append(f"{'[dry] ' if dry_run else ''}wrote {path}")
    except Exception as e:
        log.append(f"ERROR while writing: {type(e).__name__}: {e}")
        for p_str, bk_path in backups.items():
            try:
                Path(p_str).write_bytes(Path(bk_path).read_bytes())
            except Exception:
                pass
        return {
            "output": {
                "applied": [], "rolled_back": True,
                "verify_result": {"passed": False, "error": str(e)},
                "backups": backups,
            },
            "citations": [], "log": log, "tokens": {},
        }

    # 2. Run verify
    cmd = verify.get("command")
    if not cmd:
        log.append("no verify command — proposal applied without verification")
        return {
            "output": {
                "applied": applied, "rolled_back": False,
                "verify_result": {"passed": True, "skipped": True},
                "backups": backups,
            },
            "citations": [], "log": log, "tokens": {},
        }

    try:
        res = subprocess.run(
            cmd, shell=True, cwd=working_dir,
            capture_output=True, text=True, timeout=verify_timeout,
        )
        passed = res.returncode == 0
        verify_result = {
            "passed": passed,
            "exit_code": res.returncode,
            "stdout": res.stdout[-4000:],
            "stderr": res.stderr[-4000:],
            "command": cmd,
        }
        log.append(f"verify ({cmd!r}): {'PASS' if passed else f'FAIL exit={res.returncode}'}")
    except subprocess.TimeoutExpired:
        verify_result = {"passed": False, "error": f"timeout after {verify_timeout}s", "command": cmd}
        log.append(f"verify TIMEOUT after {verify_timeout}s")
        passed = False
    except Exception as e:
        verify_result = {"passed": False, "error": str(e), "command": cmd}
        log.append(f"verify error: {e}")
        passed = False

    rolled_back = False
    if not passed and not dry_run:
        for p_str, bk_path in backups.items():
            try:
                Path(p_str).write_bytes(Path(bk_path).read_bytes())
                log.append(f"rolled back {p_str}")
            except Exception as e:
                log.append(f"rollback failed for {p_str}: {e}")
        # Also delete any files that were freshly created (no backup).
        for p_str in applied:
            if p_str not in backups:
                try:
                    Path(p_str).unlink()
                    log.append(f"removed newly-created {p_str}")
                except Exception:
                    pass
        rolled_back = True

    return {
        "output": {
            "applied": applied,
            "rolled_back": rolled_back,
            "verify_result": verify_result,
            "verify_passed": bool(verify_result.get("passed")),
            "backups": backups,
        },
        "citations": [],
        "log": log,
        "tokens": {},
    }


# ─────────────────────── propose_and_apply (convenience wrapper) ───────────────────────

def template_propose_and_apply(parameters: dict) -> TemplateResult:
    """End-to-end: code_change_proposal → apply_diff_and_verify in one phase.
    Used by sub-plans that just want 'change this file with verification'.

    parameters: union of code_change_proposal and apply_diff_and_verify params
    """
    proposal_keys = (
        "change_spec", "target_files", "reference_workspaces",
        "reference_question", "top_k", "max_tokens",
    )
    proposal_params = {k: parameters[k] for k in proposal_keys if k in parameters}
    proposal_r = template_code_change_proposal(proposal_params)
    if not proposal_r["output"].get("files"):
        return {
            "output": {"proposal": proposal_r["output"], "apply": None, "verify_passed": False},
            "citations": proposal_r.get("citations", []),
            "log": proposal_r.get("log", []) + ["aborted: empty proposal"],
            "tokens": proposal_r.get("tokens", {}),
        }
    apply_keys = ("dry_run", "verify_timeout", "working_dir", "backups_dir")
    apply_params = {k: parameters[k] for k in apply_keys if k in parameters}
    # Plan-supplied verify_override wins over whatever Qwen proposed —
    # verify commands are deterministic, not LLM-judgment work.
    final_proposal = dict(proposal_r["output"])
    if "verify_override" in parameters:
        final_proposal["verify"] = parameters["verify_override"]
    apply_params["proposal"] = final_proposal
    apply_r = template_apply_diff_and_verify(apply_params)
    return {
        "output": {
            "proposal": proposal_r["output"],
            "apply": apply_r["output"],
            "verify_passed": apply_r["output"].get("verify_result", {}).get("passed", False),
        },
        "citations": proposal_r.get("citations", []),
        "log": proposal_r.get("log", []) + apply_r.get("log", []),
        "tokens": proposal_r.get("tokens", {}),
    }


# ─────────────────────── registry ───────────────────────

# ─────────────────────── analyze_file ───────────────────────

def template_analyze_file(parameters: dict) -> TemplateResult:
    """Read a single file from disk and ask Qwen a focused question about it.
    Pair with parallel_fanout to do per-file discovery across many files.

    parameters:
        file (str, required) — absolute path
        question (str, required) — what to analyse about the file
        max_chars (int, default 20000) — truncate large files before sending
        max_tokens (int, default 1000) — Qwen output budget
        response_format (dict, optional) — pass through to Qwen (e.g. JSON-mode)

    Output:
        { "file": str, "answer": str, "truncated": bool, "size_chars": int }
    """
    file_path = parameters["file"]
    question = parameters["question"]
    max_chars = int(parameters.get("max_chars", 20000))
    max_tokens = int(parameters.get("max_tokens", 1000))
    response_format = parameters.get("response_format")

    p = Path(file_path)
    if not p.exists():
        return {
            "output": {"file": file_path, "answer": "", "error": "file not found", "size_chars": 0},
            "citations": [], "log": [f"missing: {file_path}"], "tokens": {},
        }
    raw = p.read_text(errors="replace")
    truncated = len(raw) > max_chars
    content = raw[:max_chars]

    system = (
        "You are a precise code analyst. Read the file the user gives you and "
        "answer their question concretely, with line numbers and exact function/"
        "method names where applicable. If asked for JSON, produce ONLY valid JSON."
    )
    user = (
        f"## File: {file_path}{'  (TRUNCATED)' if truncated else ''}\n\n"
        f"```\n{content}\n```\n\n## Question\n{question}"
    )
    qc = qwen_client.get()
    kwargs: dict = {"max_tokens": max_tokens, "temperature": 0.1, "system": system}
    if response_format is not None:
        kwargs["response_format"] = response_format
    answer = qc.text(prompt=user, **kwargs)
    return {
        "output": {
            "file": file_path,
            "answer": answer,
            "truncated": truncated,
            "size_chars": len(raw),
        },
        "citations": [],
        "log": [f"analyzed {file_path} ({len(raw)} chars, truncated={truncated})"],
        "tokens": qc.stats(),
    }


REGISTRY: dict[str, Callable[[dict], TemplateResult]] = {
    "retrieve_then_answer": template_retrieve_then_answer,
    "parallel_fanout": template_parallel_fanout,
    "code_change_proposal": template_code_change_proposal,
    "apply_diff_and_verify": template_apply_diff_and_verify,
    "propose_and_apply": template_propose_and_apply,
    "mechanical_text_edit": template_mechanical_text_edit,
    "analyze_file": template_analyze_file,
}


def run_template(name: str, parameters: dict) -> TemplateResult:
    if name not in REGISTRY:
        raise ValueError(f"Unknown template: {name!r}. Known: {list(REGISTRY)}")
    return REGISTRY[name](parameters)
