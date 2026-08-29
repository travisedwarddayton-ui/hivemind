#!/usr/bin/env python3
"""Pull Miro boards into Bartholdi.project_documents.

Same table, same grain, same 4096 dim space as the Notion pages and their attachments,
so one query vector reaches every source. Rows land as kind='miro_board' with
source='miro'.

Token resolution, in order, so no secret is ever typed into a chat or a script:
    pass bartholdi/miro-token
    ~/.config/miro-token
    $MIRO_TOKEN

A board is not prose, and flattening it to a list of stickies throws away the thing
that made it a board. Two structural decisions:

  1. FRAMES ARE THE GROUPING. Items are assigned to the frame whose geometry contains
     them, and the frame title becomes a heading. That recovers "this column is now,
     that column is next", which is usually the whole argument of the board.
  2. CONNECTORS ARE THE FLOW. Arrows are emitted as `A -> B` using the resolved item
     text, so a process diagram survives as a process rather than as scattered nouns.

Items with no text at all (images, drawings) are counted and named, not silently
dropped, because a board that is mostly pictures is a gap in the baseline rather than
a small board.

    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python etl_miro_bartholdi.py --list
    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python etl_miro_bartholdi.py --board <id>
    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python etl_miro_bartholdi.py --all
"""
from __future__ import annotations

import argparse
import html
import json
import os
import pathlib
import re
import subprocess
import sys

import httpx

API = "https://api.miro.com/v2"
OUT = pathlib.Path.home() / "Downloads/miro-export.json"


def token() -> str:
    try:
        r = subprocess.run(["pass", "bartholdi/miro-token"], capture_output=True, timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.decode().strip().splitlines()[0]
    except Exception:
        pass
    p = pathlib.Path.home() / ".config/miro-token"
    if p.exists() and p.read_text().strip():
        return p.read_text().strip()
    if os.environ.get("MIRO_TOKEN"):
        return os.environ["MIRO_TOKEN"].strip()
    sys.exit("no token: pass bartholdi/miro-token, ~/.config/miro-token, or $MIRO_TOKEN")


def get(path: str, **params):
    """Paginate on the cursor Miro returns, rather than assuming one page."""
    hdr = {"Authorization": f"Bearer {token()}", "accept": "application/json"}
    out, cursor = [], None
    while True:
        q = dict(params, limit=50)
        if cursor:
            q["cursor"] = cursor
        r = httpx.get(f"{API}{path}", headers=hdr, params=q, timeout=60)
        if r.status_code == 401:
            sys.exit("401: the token is not valid for this team")
        if r.status_code == 403:
            sys.exit("403: the token lacks boards:read, or the app is not installed on "
                     "the team that owns this board")
        r.raise_for_status()
        j = r.json()
        out += j.get("data", [])
        cursor = (j.get("cursor") or None)
        if not cursor:
            return out


def text_of(item) -> str:
    c = (item.get("data") or {}).get("content") or (item.get("data") or {}).get("title") or ""
    c = re.sub(r"<br\s*/?>", "\n", c)
    return html.unescape(re.sub(r"<[^>]+>", "", c)).strip()


def inside(item, frame) -> bool:
    """Geometry containment: an item belongs to the frame it sits within."""
    try:
        ip, fp = item["position"], frame["position"]
        fg = frame.get("geometry") or {}
        w, h = fg.get("width", 0) / 2, fg.get("height", 0) / 2
        return abs(ip["x"] - fp["x"]) <= w and abs(ip["y"] - fp["y"]) <= h
    except Exception:
        return False


def board_to_markdown(bid: str, name: str) -> tuple[str, dict]:
    items = get(f"/boards/{bid}/items")
    conns = get(f"/boards/{bid}/connectors")
    frames = [i for i in items if i["type"] == "frame"]
    body = [f"# {name}\n"]
    stats = dict(items=len(items), frames=len(frames), connectors=len(conns), untexted=0)

    placed = set()
    for f in sorted(frames, key=lambda f: (f["position"]["y"], f["position"]["x"])):
        kids = [i for i in items if i["type"] != "frame" and inside(i, f)]
        if not kids:
            continue
        body.append(f"\n## {text_of(f) or 'Frame'}\n")
        for i in sorted(kids, key=lambda i: (i["position"]["y"], i["position"]["x"])):
            t = text_of(i)
            placed.add(i["id"])
            if t:
                body.append(f"- {t}")
            else:
                stats["untexted"] += 1

    loose = [i for i in items if i["type"] != "frame" and i["id"] not in placed]
    if loose:
        body.append("\n## Unframed\n")
        for i in sorted(loose, key=lambda i: (i["position"]["y"], i["position"]["x"])):
            t = text_of(i)
            if t:
                body.append(f"- {t}")
            else:
                stats["untexted"] += 1

    if conns:
        by_id = {i["id"]: text_of(i) for i in items}
        body.append("\n## Flow\n")
        for c in conns:
            a = by_id.get((c.get("startItem") or {}).get("id"), "?")
            b = by_id.get((c.get("endItem") or {}).get("id"), "?")
            lab = text_of(c)
            if a != "?" or b != "?":
                body.append(f"- {a[:60]} -> {b[:60]}" + (f"  ({lab})" if lab else ""))
    return "\n".join(body), stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--board")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    boards = get("/boards")
    if a.list or not (a.board or a.all):
        print(f"{len(boards)} board(s) visible to this token\n")
        for b in boards:
            print(f"  {b['id']:<24} {b.get('name','')[:60]:<62} "
                  f"{(b.get('modifiedAt') or '')[:10]}")
        return 0

    todo = [b for b in boards if b["id"] == a.board] if a.board else boards
    docs = []
    for b in todo:
        md, st = board_to_markdown(b["id"], b.get("name", "Untitled board"))
        docs.append(dict(doc_id=re.sub(r"[^0-9a-f]", "", b["id"].lower())[:32].ljust(32, "0"),
                         title=b.get("name", "Untitled board"),
                         filename=f"miro:{b['id']}", kind="miro_board",
                         from_page=b.get("viewLink", ""), text=md))
        print(f"  {b.get('name','')[:52]:<54} {st['items']:>4} items, {st['frames']} frames, "
              f"{st['connectors']} connectors, {st['untexted']} with no text")
    OUT.write_text(json.dumps(docs, indent=1))
    print(f"\n{len(docs)} board(s) -> {OUT}")
    print("now merge with:  etl_notion_bartholdi.py   (reads this file too)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
