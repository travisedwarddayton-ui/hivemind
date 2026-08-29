#!/usr/bin/env python3
"""Add the PFG current state data architecture to the existing PFG Miro board.

Drawn as shapes and real connectors rather than a picture, so the team can move a box,
re route a line, or drop the target state on top of it. Solid connectors are moved by
an application, dashed are batch or manual. Red outline marks a component that is doing
a job it was not built for, or data that never reaches a system at all.

Defects are pinned as red markers at the stage where they occur, numbered to the
diagnosis list placed beside the diagram, so the failure is visible in place.

Everything traces to Bartholdi.project_documents: the systems and the four named flows
come from the Cartographie SI in IT_PFG_Synthese_2.pdf, the defects from the Pareto
audit's transversal irritants and the DSI audit's critical review.

Idempotent: the frame is created only if a frame of that title is not already present.

    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python miro_pfg_architecture.py
"""
from __future__ import annotations

import pathlib
import sys
import time
import urllib.parse

import httpx

API = "https://api.miro.com/v2"
BOARD = "uXjVH2BLC04="                      # PFG, Planet Fitness Group
TOKEN = (pathlib.Path.home() / ".config/miro-token").read_text().strip()
H = {"Authorization": f"Bearer {TOKEN}", "accept": "application/json",
     "content-type": "application/json"}
BE = urllib.parse.quote(BOARD, safe="")

NAVY, GOLD, GREY, RED = "#1b2a4a", "#d4a843", "#6b7280", "#b3392f"
OFF, LINE = "#f8f8fa", "#8fa0bd"
FRAME_TITLE = "Current state data architecture"

# the frame sits below the existing narrative frames
OX, OY = 0, 1700
COLW, ROWH = 470, 300

STAGES = [
    ("01 Origination", "where data is created"),
    ("02 Systems of record", "where it is kept"),
    ("03 Integration", "how it moves"),
    ("04 Aggregation", "where it is joined"),
    ("05 Consumption", "who decides on it"),
]

# key, row, col, span, title, sub, alarm
NODES = [
    ("web",   0, 0, 1, "Public sites",        "planetfitnessgroup.com, lesmills.fr and .it, jobifit.com", 0),
    ("space", 0, 1, 1, "Client space",        "planet-fitness.com, fitness.fr, mon-compte", 0),
    ("fitex", 0, 2, 1, "FITEX events",        "fitex-event.com, Eventmaker", 0),
    ("dark",  0, 3, 1, "Field and inbox",     "quotes, chats, PDFs. Never enters a system", 1),
    ("sf",    1, 0, 1, "Salesforce",          "Sales and Marketing Cloud. The centre of the SI", 0),
    ("sage",  1, 1, 1, "Sage 100C",           "Accounting, gestion co., ACS. Internal RDS", 0),
    ("appli", 1, 2, 1, "APPLI PFG",           "HBX 3.0 FR and BE, PLANET CAMPUS, ACS", 0),
    ("m365",  1, 3, 1, "Microsoft 365",       "SharePoint, OneDrive, Teams, Wrike, Zoho Books", 0),
    ("conn",  2, 0, 2, "Connector 4CAD and OTDRM", "Sage to Salesforce, no manual re entry", 0),
    ("hub",   2, 2, 2, "HUB, four named flows",    "Articles, Clients, Commandes, Abonnements", 0),
    ("pbi",   3, 0, 2, "Power BI",            "The de facto warehouse. Aggregation a posteriori, not a store", 1),
    ("xls",   3, 2, 2, "Shadow spreadsheets", "Excel outside the CRM. Pipelines, training, Aqua forecasts", 1),
    ("comex", 4, 0, 1, "Executive committee", "Reports at J+10 to J+15", 1),
    ("depts", 4, 1, 2, "Twelve departments",  "Twelve audits, irritants in every one", 0),
    ("shad",  4, 3, 1, "Individual AI use",   "Personal ChatGPT, prompts unshared", 1),
]

# a, b, caption, dashed
EDGES = [
    ("web", "sf", "leads", 0), ("space", "sf", "accounts", 0),
    ("space", "appli", "subscriptions", 0), ("fitex", "sf", "contacts", 0),
    ("fitex", "m365", "", 0),
    ("sf", "conn", "", 0), ("sage", "conn", "", 0),
    ("appli", "hub", "", 0), ("m365", "hub", "", 0),
    ("conn", "pbi", "batch", 1), ("hub", "pbi", "batch", 1),
    ("sf", "xls", "export", 1), ("sage", "xls", "export", 1),
    ("dark", "xls", "by hand", 1),
    ("pbi", "comex", "J+10 to J+15", 1), ("pbi", "depts", "", 1),
    ("xls", "depts", "", 1), ("depts", "shad", "", 1),
]

DEFECTS = [
    (1, "Double entry, systematically", 1),
    (2, "No persistence layer. Nothing lands and is kept", 3),
    (3, "Latency of indicators, J+10 to J+15", 4),
    (4, "Shadow spreadsheets, no single reference", 3),
    (5, "Dark data. The flagship input is in no system", 0),
    (6, "No catalog, no lineage, no quality management", 2),
    (7, "Ungoverned AI, GDPR exposure", 4),
    (8, "No data engineer and no data scientist", 2),
]


def api(method: str, path: str, **kw):
    """Retry 5xx: Miro returns an internal error while a board is still settling."""
    for attempt in range(5):
        r = httpx.request(method, f"{API}{path}", headers=H, timeout=60, **kw)
        if r.status_code < 400:
            return r.json() if r.text else {}
        if r.status_code >= 500 and attempt < 4:
            time.sleep(2 * (attempt + 1))
            continue
        raise SystemExit(f"{method} {path} -> {r.status_code}: {r.text[:280]}")


def shape(x, y, w, h, html, fill, border, tcol=NAVY, size=13):
    return api("POST", f"/boards/{BE}/shapes", json={
        "data": {"content": html, "shape": "round_rectangle"},
        "style": {"fillColor": fill, "borderColor": border, "borderWidth": "2",
                  "color": tcol, "fontSize": str(size), "textAlign": "left",
                  "textAlignVertical": "middle"},
        "position": {"x": x, "y": y}, "geometry": {"width": w, "height": h}})["id"]


def text(x, y, w, html, size=14, col=NAVY):
    return api("POST", f"/boards/{BE}/texts", json={
        "data": {"content": html},
        "style": {"color": col, "fontSize": str(size), "textAlign": "left"},
        "position": {"x": x, "y": y}, "geometry": {"width": w}})["id"]


def main() -> int:
    items = api("GET", f"/boards/{BE}/items", params={"limit": 50}).get("data", [])
    for i in items:
        if i["type"] == "frame" and (i.get("data") or {}).get("title") == FRAME_TITLE:
            print("frame already present, nothing to do")
            return 0

    fw, fh = COLW * 4 + 260, ROWH * 5 + 300
    api("POST", f"/boards/{BE}/frames", json={
        "data": {"format": "custom", "title": FRAME_TITLE, "type": "freeform"},
        "position": {"x": OX + fw / 2 - 200, "y": OY + fh / 2},
        "geometry": {"width": fw, "height": fh}})
    time.sleep(2)

    ids = {}
    for r, (name, sub) in enumerate(STAGES):
        y = OY + 120 + r * ROWH
        text(OX - 150, y, 250, f"<p><b>{name}</b></p><p>{sub}</p>", 12, GOLD)

    for key, row, col, span, title, sub, alarm in NODES:
        w = COLW * span - 40
        x = OX + 90 + col * COLW + (w / 2) - (COLW * span - 40) / 2 + (w / 2)
        y = OY + 120 + row * ROWH
        html = f"<p><b>{title}</b></p><p>{sub}</p>"
        ids[key] = shape(x, y, w, 110, html, "#fdf6f5" if alarm else OFF,
                         RED if alarm else "#c9d3e6")
    print(f"  {len(ids)} systems placed")

    n = 0
    for a, b, cap, dashed in EDGES:
        body = {"startItem": {"id": ids[a]}, "endItem": {"id": ids[b]},
                "shape": "curved",
                "style": {"strokeColor": LINE, "strokeWidth": "2",
                          "strokeStyle": "dashed" if dashed else "normal",
                          "endStrokeCap": "arrow"}}
        if cap:
            body["captions"] = [{"content": cap}]
        api("POST", f"/boards/{BE}/connectors", json=body)
        n += 1
    print(f"  {n} connectors drawn")

    for num, label, row in DEFECTS:
        y = OY + 120 + row * ROWH - 92
        x = OX + 90 + 4 * COLW + 120
        shape(x, y + (num % 2) * 46, 380, 56,
              f"<p><b>{num}.</b> {label}</p>", "#fdf6f5", RED, RED, 12)
    print(f"  {len(DEFECTS)} defects pinned")

    text(OX - 150, OY + 120 + 5 * ROWH, 900,
         "<p><b>Velocity.</b> No real time path exists anywhere in this estate. Solid "
         "lines are moved by an application, dashed are batch or manual. Every line "
         "entering the aggregation layer is dashed, and measured reporting latency is "
         "J+10 to J+15.</p>", 13, GREY)
    text(OX - 150, OY + 190 + 5 * ROWH, 900,
         "<p><b>Defect 2 causes four of the others.</b> Double entry, latency, shadow "
         "spreadsheets and the missing catalogue are all symptoms of one thing: nowhere "
         "that data lands and is kept before it is looked at. The flagship use case "
         "needs historical quotes made queryable before an agent can price anything. "
         "That is the same deposit.</p>", 13, NAVY)

    print(f"\nhttps://miro.com/app/board/{BOARD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
