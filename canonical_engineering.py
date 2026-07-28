"""Canonical engineering LangGraph — every piece of work flows through here.

Design (per [[feedback-no-api-self-calls]]):
    INTERACTIVE LAYER (this Claude Code session)
        User + me clarify requirement, produce a Plan dict.
        Plan is INPUT to the graph below — not produced by it.

    AUTONOMOUS LAYER (this file)
        validate_plan → retrieve_context → persist_requirement →
        execute_phases (Qwen workers, dispatches templates) →
        run_qa (deterministic + Qwen-as-judge) →
        finalize OR escalate

Auto-retry on QA failure up to MAX_RETRIES, then escalate with full state.
Escalation is non-fatal here: it prints + saves the failure state for the
architect (me) to pick up on the next turn.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import uuid as _uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import lancedb
import pyarrow as pa
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

import graph_templates
import voyage_embedder

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")
REQUIREMENTS_TABLE = "requirements"
STATE_DIR = Path.home() / ".claude" / "cache" / "hivemind-canonical"
LOG_PATH = STATE_DIR / "canonical.log"
ESCALATIONS_DIR = STATE_DIR / "escalations"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"
MAX_RETRIES = 3


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# ─────────────────────── plan schema ───────────────────────

REQUIRED_PHASE_FIELDS = {"name", "template", "parameters"}
VALID_ACCEPTANCE_KINDS = {"non_empty", "min_citations", "matches_regex", "min_length", "verify_passed"}


def validate_plan_dict(plan: dict) -> list[str]:
    """Returns a list of validation errors (empty = valid)."""
    errs: list[str] = []
    if "goal" not in plan or not isinstance(plan["goal"], str):
        errs.append("plan.goal must be a non-empty string")
    phases = plan.get("phases") or []
    if not isinstance(phases, list) or not phases:
        errs.append("plan.phases must be a non-empty list")
    for i, ph in enumerate(phases):
        if not isinstance(ph, dict):
            errs.append(f"phases[{i}] must be a dict")
            continue
        missing = REQUIRED_PHASE_FIELDS - ph.keys()
        if missing:
            errs.append(f"phases[{i}] missing fields: {sorted(missing)}")
            continue
        if ph["template"] not in graph_templates.REGISTRY:
            errs.append(
                f"phases[{i}].template={ph['template']!r} is not registered. "
                f"Known: {list(graph_templates.REGISTRY)}"
            )
        for j, a in enumerate(ph.get("acceptance") or []):
            if not isinstance(a, dict) or "kind" not in a:
                errs.append(f"phases[{i}].acceptance[{j}] must be {{kind, ...}}")
                continue
            if a["kind"] not in VALID_ACCEPTANCE_KINDS:
                errs.append(
                    f"phases[{i}].acceptance[{j}].kind={a['kind']!r} invalid. "
                    f"Known: {sorted(VALID_ACCEPTANCE_KINDS)}"
                )
    return errs


def ensure_requirements_table() -> "lancedb.Table":
    db = lancedb.connect(URI)
    existing = list(getattr(db.list_tables(), "tables", None) or [])
    if REQUIREMENTS_TABLE in existing:
        return db.open_table(REQUIREMENTS_TABLE)
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("goal", pa.string()),
        pa.field("plan_json", pa.string()),
        pa.field("status", pa.string()),
        pa.field("source_session", pa.string()),
        pa.field("created_at", pa.timestamp("us", tz="UTC")),
        pa.field("updated_at", pa.timestamp("us", tz="UTC")),
        pa.field("result_summary", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), voyage_embedder.DEFAULT_DIM)),
    ])
    return db.create_table(REQUIREMENTS_TABLE, schema=schema)


# ─────────────────────── acceptance checks ───────────────────────

def _check_non_empty(criterion: dict, output: dict, citations: list) -> tuple[bool, str]:
    field = criterion.get("field", "answer")
    v = output.get(field)
    ok = bool(v and str(v).strip())
    return ok, f"non_empty[{field}]: {'ok' if ok else 'EMPTY'}"


def _check_min_citations(criterion: dict, output: dict, citations: list) -> tuple[bool, str]:
    n = int(criterion.get("n", 1))
    ok = len(citations) >= n
    return ok, f"min_citations[{n}]: got {len(citations)} -> {'ok' if ok else 'TOO_FEW'}"


def _check_min_length(criterion: dict, output: dict, citations: list) -> tuple[bool, str]:
    field = criterion.get("field", "answer")
    n = int(criterion.get("n", 50))
    v = str(output.get(field) or "")
    ok = len(v) >= n
    return ok, f"min_length[{field}>={n}]: got {len(v)} -> {'ok' if ok else 'TOO_SHORT'}"


def _check_matches_regex(criterion: dict, output: dict, citations: list) -> tuple[bool, str]:
    import re
    field = criterion.get("field", "answer")
    pat = criterion["pattern"]
    v = str(output.get(field) or "")
    ok = bool(re.search(pat, v))
    return ok, f"matches_regex[{field} ~ /{pat}/]: {'ok' if ok else 'NO_MATCH'}"


def _check_verify_passed(criterion: dict, output: dict, citations: list) -> tuple[bool, str]:
    field = criterion.get("field", "verify_passed")
    v = output.get(field)
    ok = v is True
    return ok, f"verify_passed[{field}]: {v}"


ACCEPTANCE_CHECKS = {
    "non_empty": _check_non_empty,
    "min_citations": _check_min_citations,
    "min_length": _check_min_length,
    "matches_regex": _check_matches_regex,
    "verify_passed": _check_verify_passed,
}


def run_acceptance(phase: dict, phase_result: dict) -> tuple[bool, list[str]]:
    output = phase_result.get("output", {})
    citations = phase_result.get("citations", [])
    all_ok = True
    notes: list[str] = []
    for crit in phase.get("acceptance") or []:
        fn = ACCEPTANCE_CHECKS.get(crit["kind"])
        if fn is None:
            notes.append(f"unknown acceptance kind: {crit['kind']}")
            all_ok = False
            continue
        ok, note = fn(crit, output, citations)
        notes.append(note)
        all_ok = all_ok and ok
    return all_ok, notes


# ─────────────────────── graph state ───────────────────────

class CanonicalState(TypedDict, total=False):
    requirement_id: str
    plan: dict
    validation_errors: list[str]
    related_context: list[dict]
    phase_results: list[dict]    # one entry per phase: {phase, attempt, ok, notes, result}
    qa_results: list[dict]
    rows_written: int
    status: str                  # "ok" | "failed" | "escalated"
    escalation_path: str         # filesystem path if escalated


# ─────────────────────── nodes ───────────────────────

def node_validate_plan(state: CanonicalState) -> CanonicalState:
    errs = validate_plan_dict(state["plan"])
    if errs:
        log(f"plan validation FAILED: {errs}")
        return {"validation_errors": errs, "status": "failed"}
    log(f"plan validated: goal={state['plan']['goal']!r} phases={len(state['plan']['phases'])}")
    return {"validation_errors": []}


def node_retrieve_context(state: CanonicalState) -> CanonicalState:
    """Pull related prior work from memories so the requirement isn't done in a vacuum."""
    goal = state["plan"]["goal"]
    try:
        qvec = voyage_embedder.get().embed([goal], input_type="query")[0]
        db = lancedb.connect(URI)
        related: list[dict] = []
        for tname in ("memories",):
            t = db.open_table(tname)
            rows = t.search(qvec).metric("cosine").limit(6).to_list()
            for r in rows:
                r.pop("embedding", None)
                related.append({"table": tname, **{k: r.get(k) for k in
                                                   ("id", "workspace", "kind", "summary", "content")}})
        log(f"retrieve_context: {len(related)} related memories")
        return {"related_context": related}
    except Exception as e:
        log(f"retrieve_context: WARN {type(e).__name__}: {e} — continuing without context")
        return {"related_context": []}


def node_persist_requirement(state: CanonicalState) -> CanonicalState:
    table = ensure_requirements_table()
    rid = state.get("requirement_id") or _uuid.uuid4().hex
    goal = state["plan"]["goal"]
    plan_json = json.dumps(state["plan"], default=str)
    now = datetime.now(timezone.utc)
    vec = voyage_embedder.get().embed([goal + "\n\n" + plan_json[:4000]], input_type="document")[0]
    row = {
        "id": rid,
        "goal": goal,
        "plan_json": plan_json,
        "status": "executing",
        "source_session": os.environ.get("HIVEMIND_SOURCE_SESSION", "interactive"),
        "created_at": now,
        "updated_at": now,
        "result_summary": "",
        "embedding": vec,
    }
    (
        table.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute([row])
    )
    log(f"persist_requirement: id={rid}")
    return {"requirement_id": rid}


def node_execute_phases(state: CanonicalState) -> CanonicalState:
    """Walk phases in order. Per phase: run template → acceptance → retry up to MAX_RETRIES."""
    plan = state["plan"]
    phase_results: list[dict] = list(state.get("phase_results") or [])
    for phase in plan["phases"]:
        ok = False
        notes: list[str] = []
        result: dict = {}
        for attempt in range(1, MAX_RETRIES + 1):
            t0 = time.time()
            try:
                result = graph_templates.run_template(phase["template"], phase["parameters"])
            except Exception as e:
                log(f"phase {phase['name']} attempt {attempt}: ERROR {type(e).__name__}: {e}")
                phase_results.append({
                    "phase": phase["name"],
                    "attempt": attempt,
                    "ok": False,
                    "notes": [f"exception: {type(e).__name__}: {e}"],
                    "result": {},
                    "took_s": time.time() - t0,
                })
                continue
            ok, notes = run_acceptance(phase, result)
            phase_results.append({
                "phase": phase["name"],
                "attempt": attempt,
                "ok": ok,
                "notes": notes,
                "result": result,
                "took_s": time.time() - t0,
            })
            log(f"phase {phase['name']} attempt {attempt}: {'PASS' if ok else 'FAIL'} ({notes})")
            if ok:
                break
        if not ok:
            log(f"phase {phase['name']}: exhausted {MAX_RETRIES} retries — short-circuiting")
            return {"phase_results": phase_results, "status": "failed"}
    return {"phase_results": phase_results, "status": "ok"}


def node_finalize(state: CanonicalState) -> CanonicalState:
    """Mark the requirement done in LanceDB; emit a short result_summary."""
    table = ensure_requirements_table()
    last = (state.get("phase_results") or [])[-1] if state.get("phase_results") else {}
    out = last.get("result", {}).get("output", {})
    summary_parts = []
    if isinstance(out, dict):
        if "answer" in out:
            summary_parts.append(f"answer: {str(out['answer'])[:200]}…")
        if "n_chunks" in out:
            summary_parts.append(f"chunks: {out['n_chunks']}")
    summary = " | ".join(summary_parts) or json.dumps(out, default=str)[:400]
    rid = state["requirement_id"]
    db = lancedb.connect(URI)
    t = db.open_table(REQUIREMENTS_TABLE)
    t.update(where=f"id = '{rid}'",
             values={"status": "done",
                     "updated_at": datetime.now(timezone.utc),
                     "result_summary": summary})
    log(f"finalize: requirement {rid} done — {summary}")
    return {"status": "ok"}


def node_escalate(state: CanonicalState) -> CanonicalState:
    """Persist full failure state to disk so the architect (me) can pick it up."""
    ESCALATIONS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = state.get("requirement_id", "unknown")
    path = ESCALATIONS_DIR / f"{stamp}_{rid}.json"
    payload = {
        "requirement_id": rid,
        "plan": state.get("plan"),
        "validation_errors": state.get("validation_errors", []),
        "phase_results": state.get("phase_results", []),
        "related_context": state.get("related_context", []),
    }
    path.write_text(json.dumps(payload, default=str, indent=2))
    log(f"escalate: wrote {path}")
    # Mark in LanceDB so it's visible.
    try:
        db = lancedb.connect(URI)
        t = db.open_table(REQUIREMENTS_TABLE)
        t.update(where=f"id = '{rid}'",
                 values={"status": "escalated",
                         "updated_at": datetime.now(timezone.utc),
                         "result_summary": f"escalated: see {path.name}"})
    except Exception as e:
        log(f"escalate: WARN couldn't update LanceDB status: {e}")
    return {"escalation_path": str(path), "status": "escalated"}


# ─────────────────────── conditional edges ───────────────────────

def after_validate(state: CanonicalState) -> str:
    return "escalate" if state.get("validation_errors") else "retrieve_context"


def after_execute(state: CanonicalState) -> str:
    return "finalize" if state.get("status") == "ok" else "escalate"


# ─────────────────────── graph build ───────────────────────

def build_graph(checkpointer):
    g = StateGraph(CanonicalState)
    g.add_node("validate_plan", node_validate_plan)
    g.add_node("retrieve_context", node_retrieve_context)
    g.add_node("persist_requirement", node_persist_requirement)
    g.add_node("execute_phases", node_execute_phases)
    g.add_node("finalize", node_finalize)
    g.add_node("escalate", node_escalate)

    g.add_edge(START, "validate_plan")
    g.add_conditional_edges("validate_plan", after_validate,
                            {"retrieve_context": "retrieve_context", "escalate": "escalate"})
    g.add_edge("retrieve_context", "persist_requirement")
    g.add_edge("persist_requirement", "execute_phases")
    g.add_conditional_edges("execute_phases", after_execute,
                            {"finalize": "finalize", "escalate": "escalate"})
    g.add_edge("finalize", END)
    g.add_edge("escalate", END)
    return g.compile(checkpointer=checkpointer)


# ─────────────────────── entrypoint ───────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="Path to a plan.json file.")
    args = ap.parse_args()

    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    thread_id = f"canon:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}:{_uuid.uuid4().hex[:6]}"
    graph = build_graph(checkpointer)

    initial: CanonicalState = {"plan": plan}
    final = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}, "recursion_limit": 60})

    # Compact result print for the architect's chat view.
    out = {
        "status": final.get("status"),
        "requirement_id": final.get("requirement_id"),
        "escalation": final.get("escalation_path"),
        "phases": [
            {
                "phase": pr["phase"],
                "attempt": pr["attempt"],
                "ok": pr["ok"],
                "took_s": round(pr.get("took_s", 0.0), 2),
                "notes": pr["notes"],
                "output_preview": (
                    str(pr.get("result", {}).get("output", {}))[:280]
                ),
            }
            for pr in (final.get("phase_results") or [])
        ],
    }
    print(json.dumps(out, default=str, indent=2))
    return 0 if final.get("status") == "ok" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log(f"ERROR: {type(e).__name__}: {e}")
        raise
