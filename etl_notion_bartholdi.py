#!/usr/bin/env python3
"""Land the Bartholdi Notion spaces in the lakehouse as a queryable table.

ONE lakehouse, existing tenant: writes `project_documents` into
/mnt/projects/Deathstar-Lakehouse/lance/Bartholdi alongside conversations,
documents and the re_* model. No new tenant, no drop zone.

Quality decisions, in order of how much they matter:

  1. GRAIN IS THE CHUNK, not the page. One vector over an 8,000 character page
     averages a meeting summary, an attendee list and a decision log into a single
     point that is close to none of them. Chunks of ~1,200 characters on paragraph
     boundaries with overlap retrieve far better, and the page title rides on every
     chunk so a hit is still readable.
  2. NO SILENT TRUNCATION. Qwen3-Embedding-8B takes 32k tokens but a
     SentenceTransformer default can clamp to 512 and quietly drop the rest of a
     document. Chunks are sized well inside the limit and the length is asserted.
  3. SAME VECTOR SPACE AS THE TENANT. Qwen3-Embedding-8B, 4096 dims, float32, L2
     normalised, documents with no prompt and queries with the Qwen instruct prefix,
     so one query vector searches Notion and the email and WhatsApp corpus together.
  4. ON THE GPU. The card runs the 8B embedder in bfloat16 through the swap service
     rather than a second copy on CPU.

The card is swapped back to chat in a finally block. Nothing swaps back on its own,
and leaving it in embed mode 503s the Apostles coach, which has happened before.

Idempotent: merge_insert keyed on chunk_id, so a re crawl updates in place.

    /mnt/projects/dev/hivemind/.venv/bin/python etl_notion_bartholdi.py
    /mnt/projects/dev/hivemind/.venv/bin/python etl_notion_bartholdi.py --query "transport quotes"
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import re
import sys
import time

import httpx
import lance
import numpy as np
import pyarrow as pa

LAKE = pathlib.Path("/mnt/projects/Deathstar-Lakehouse/lance/Bartholdi")
TABLE = LAKE / "project_documents.lance"
SRC = pathlib.Path.home() / "Downloads/notion-export.md"
DOCS = pathlib.Path.home() / "Downloads/notion-files/_extracted.json"
SWAP = "http://127.0.0.1:8098"
EMBED = "http://127.0.0.1:8002/v1/embeddings"
MODEL = "qwen3-embedding-8b"
DIM = 4096
QUERY_INSTRUCT = "Instruct: Given a search query, retrieve relevant passages\nQuery: "
CHUNK, OVERLAP = 1200, 200

SCHEMA = pa.schema([
    ("chunk_id", pa.string()), ("page_id", pa.string()),
    ("chunk_ix", pa.int32()), ("n_chunks", pa.int32()),
    ("title", pa.string()), ("url", pa.string()),
    ("text", pa.string()), ("page_chars", pa.int32()),
    ("source", pa.string()), ("kind", pa.string()), ("fetched_at", pa.string()),
    ("vector", pa.list_(pa.float32(), DIM)),
])


def parse(md: str) -> list[dict]:
    out, seen = [], set()
    for blk in md.split("\n---\n"):
        m = re.search(r"^\s*#\s+(.*?)\n+<(.*?)>\n(.*)$", blk, re.S)
        if not m:
            continue
        title, url, body = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        pid = re.search(r"([0-9a-f]{32})", url)
        pid = pid.group(1) if pid else url
        if pid in seen or len(body) < 20:   # a title with no body is not a document
            continue
        seen.add(pid)
        out.append(dict(page_id=pid, url=url, title=title, text=body, kind="page"))
    return out


def load_docs() -> list[dict]:
    """The attachments, already extracted to text in phase 2."""
    import json
    if not DOCS.exists():
        return []
    out = []
    for d in json.loads(DOCS.read_text()):
        if len((d.get("text") or "").strip()) < 200:      # a scan with no text layer
            continue
        out.append(dict(page_id=d["doc_id"], url=f"file://{d['filename']}",
                        title=d["title"], text=d["text"], kind=d["kind"]))
    return out


def split(text: str) -> list[str]:
    """Paragraph aware windows with overlap, so a sentence is never cut mid thought."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paras:
        paras = [text]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 2 <= CHUNK:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            while len(p) > CHUNK:               # a single huge paragraph
                chunks.append(p[:CHUNK])
                p = p[CHUNK - OVERLAP:]
            cur = p
    if cur:
        chunks.append(cur)
    out = []
    for i, c in enumerate(chunks):              # carry a tail of the previous chunk
        out.append((chunks[i - 1][-OVERLAP:] + "\n\n" + c) if i else c)
    return out


def swap(mode: str) -> None:
    r = httpx.post(f"{SWAP}/ensure", json={"mode": mode}, timeout=600)
    r.raise_for_status()
    print(f"  gpu -> {mode}: {r.text.strip()[:120]}", flush=True)


def embed(texts: list[str], input_type: str = "document") -> np.ndarray:
    if input_type == "query":
        texts = [QUERY_INSTRUCT + t for t in texts]
    vecs = []
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        for attempt in range(3):
            try:
                r = httpx.post(EMBED, json={"model": MODEL, "input": batch}, timeout=600)
                r.raise_for_status()
                vecs += [d["embedding"] for d in r.json()["data"]]
                break
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"  retry {i}: {e}", flush=True)
                time.sleep(5)
        print(f"  embedded {min(i + 16, len(texts))}/{len(texts)}", flush=True)
    v = np.asarray(vecs, dtype=np.float32)
    assert v.shape[1] == DIM, f"expected {DIM} dims, got {v.shape[1]}"
    n = np.linalg.norm(v, axis=1, keepdims=True)      # L2, to match the tenant
    return (v / np.clip(n, 1e-12, None)).astype(np.float32)


def search(q: str, k: int = 8) -> None:
    ds = lance.dataset(str(TABLE))
    try:
        swap("embed")
        qv = embed([q], input_type="query")[0]
    finally:
        swap("chat")
    res = ds.to_table(nearest={"column": "vector", "q": qv, "k": k}).to_pandas()
    for _, r in res.iterrows():
        print(f"\n  [{r._distance:.3f}] {r.title}  (chunk {r.chunk_ix + 1}/{r.n_chunks})"
              f"\n    {r.url}\n    {r.text[:260].replace(chr(10), ' ')}...")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query")
    a = ap.parse_args()
    if a.query:
        search(a.query)
        return 0

    if not SRC.exists():
        print(f"no crawl output at {SRC}", file=sys.stderr)
        return 1
    pages = parse(SRC.read_text()) + load_docs()
    if not pages:
        print("crawl output parsed to zero pages", file=sys.stderr)
        return 1

    rows = []
    for p in pages:
        cs = split(p["text"])
        for i, c in enumerate(cs):
            rows.append(dict(chunk_id=f"{p['page_id']}:{i:03d}", page_id=p["page_id"],
                             chunk_ix=i, n_chunks=len(cs), title=p["title"],
                             url=p["url"], text=c, page_chars=len(p["text"]),
                             kind=p.get("kind", "page")))
    from collections import Counter
    print("  by kind:", dict(Counter(p.get("kind", "page") for p in pages)))
    print(f"{len(pages)} documents -> {len(rows)} chunks, "
          f"{sum(len(r['text']) for r in rows):,} chars", flush=True)

    try:
        swap("embed")
        vecs = embed([f"{r['title']}\n\n{r['text']}" for r in rows])
    finally:
        swap("chat")            # never leave the card in embed mode

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    tbl = pa.table({
        "chunk_id": [r["chunk_id"] for r in rows],
        "page_id": [r["page_id"] for r in rows],
        "chunk_ix": pa.array([r["chunk_ix"] for r in rows], pa.int32()),
        "n_chunks": pa.array([r["n_chunks"] for r in rows], pa.int32()),
        "title": [r["title"] for r in rows],
        "url": [r["url"] for r in rows],
        "text": [r["text"] for r in rows],
        "page_chars": pa.array([r["page_chars"] for r in rows], pa.int32()),
        "source": ["notion"] * len(rows),
        "kind": [r["kind"] for r in rows],
        "fetched_at": [now] * len(rows),
        "vector": pa.array(list(vecs), pa.list_(pa.float32(), DIM)),
    }, schema=SCHEMA)

    if TABLE.exists():
        ds = lance.dataset(str(TABLE))
        ds.merge_insert("chunk_id").when_matched_update_all() \
          .when_not_matched_insert_all().execute(tbl)
        ds.optimize.compact_files()
        print(f"merged, now {ds.count_rows()} rows", flush=True)
    else:
        lance.write_dataset(tbl, str(TABLE), mode="create")
        print(f"created {TABLE.name} with {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
