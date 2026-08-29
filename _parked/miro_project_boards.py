#!/usr/bin/env python3
"""Create one Miro board per project, populated from the lakehouse baseline.

Content is not invented here. Every sticky traces to Bartholdi.project_documents or to
the conversations corpus, and anything that could not be established is written on the
board as an open question rather than left off it, on the same principle as the gaps
page in the debrief: a board that hides its holes reads as complete when it is not.

Layout: one frame per section, laid left to right, so a reader moves Snapshot,
Committed, State, Risk, Next. Sticky colour carries status, matching the convention
already used elsewhere: green settled, yellow in motion, red needs a decision.

Idempotent by name: a board whose name already exists on the team is skipped rather
than duplicated. Miro has no upsert, so re running this adds nothing.

    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python miro_project_boards.py --dry-run
    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python miro_project_boards.py
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import httpx

API = "https://api.miro.com/v2"
TOKEN = (pathlib.Path.home() / ".config/miro-token").read_text().strip()
H = {"Authorization": f"Bearer {TOKEN}", "accept": "application/json",
     "content-type": "application/json"}

GREEN, AMBER, RED, GREY = "light_green", "light_yellow", "light_pink", "gray"

PROJECTS = [
    dict(
        name="PFG · Planet Fitness Group",
        desc="Flagship engagement. Letztec to PFG, AI programme. State as at 30 July 2026.",
        frames=[
            ("Snapshot", [
                (GREEN, "Client: Planet Fitness Group\nVanessa Jodar, CEO\nChristophe Andanson, President"),
                (GREEN, "Contracting entity: Letztec, Luxembourg\nReverse charge VAT to France"),
                (GREEN, "Fee: 60 000 EUR HT fixed\nExpenses capped at 5%"),
                (GREY, "Bartholdi team: Yves Cabanac, Rafael Zamora,\nFrancois Hoehlinger, Pascal Riviere,\nThomas Gultzgoff"),
                (GREY, "Partners: Oreus.ai, Dev-ID, Digicode"),
            ]),
            ("Committed", [
                (RED, "Term: 12 weeks firm\nStart 4 May 2026\nENDED 27 July 2026"),
                (RED, "Extension window closed 12 July\nNo signed avenant found in the corpus"),
                (AMBER, "Deliverable 01 Awareness, J0 to J15"),
                (AMBER, "Deliverable 02 Automation recommendations, J15 to J45"),
                (RED, "Deliverable 03 One to two automations IN PRODUCTION, J30 to J85"),
                (AMBER, "Deliverable 04 Target architecture, J45 to J90"),
                (GREY, "Extra days: 1 500 EUR Director, 1 200 EUR Mentor\nNon solicit 24 months"),
            ]),
            ("State", [
                (GREEN, "12 departmental audits complete\nplus DSI audit and critical review"),
                (GREEN, "28 AI use cases mapped\nbenchmarked vs Zenoti and Technogym"),
                (GREEN, "Pareto: 6 initiatives carry 80% of impact"),
                (GREEN, "Pilot selected: Agent Concierge Clubs\n2 500 clubs, 48 countries"),
                (RED, "Two workstreams only confirmed 23 July,\nfour days before term ended"),
                (RED, "Nothing evidenced running in production"),
                (AMBER, "Steering committee not yet scheduled,\nblocked on client since 24 July"),
            ]),
            ("Risk and open decisions", [
                (RED, "Contract position unknown:\nexpired, extended, or tacit continuation?"),
                (RED, "CTO validation gate defined 30 June\nand currently unmanned"),
                (AMBER, "Oreus or Claude for PFG?\nTwo questions being treated as one"),
                (AMBER, "Client IT lead still had no Oreus access on 23 July"),
                (RED, "Supply Chain at zero process maturity.\nQuick and dirty build agreed under pressure"),
                (AMBER, "No persistence layer: Power BI aggregates\nafter the fact, reports land J+10 to J+15"),
            ]),
            ("Next", [
                (RED, "1. Establish the contractual position"),
                (RED, "2. Reconcile the production commitment\nbefore the steering committee"),
                (AMBER, "3. Take the validation gate"),
                (GREY, "Upsell in flight: CRM data quality\nand commercial discipline"),
            ]),
            ("Not known", [
                (GREY, "No invoices or payment records anywhere.\nWhether the fee was collected is unknown"),
                (GREY, "No signed extension found.\nAbsence of evidence, not evidence of absence"),
                (GREY, "Supply chain process doc is an image\nwith no text layer, unread"),
            ]),
        ]),
    dict(
        name="BCN · Barcelona real estate intelligence",
        desc="Private investor prospect via Bartholdi. Costa Brava lunch 10 August 2026.",
        frames=[
            ("Snapshot", [
                (GREEN, "Prospect: private investor,\nmember of Arnaud's YPO forum"),
                (GREEN, "Buys individual TENANTED residential\nplus some offices. Not large offices, not data centres"),
                (GREEN, "Barcelona only. He said explicitly\nthere is no need to extend"),
                (AMBER, "Lunch 10 August, Costa Brava.\nArnaud, Eshilla and the prospect"),
            ]),
            ("Committed", [
                (AMBER, "Two or three solutions that exist"),
                (AMBER, "Two or three builds that could be done"),
                (GREY, "Purpose is credibility, not a proposal.\nClose is a September working session"),
            ]),
            ("State", [
                (GREEN, "Working app built and running\nbri.realtimedata.ai"),
                (GREEN, "Reads a live lakehouse: listings, transactions,\ncertificates, barri boundaries"),
                (GREEN, "Investment scoring with verdicts,\nnot a shopper's search"),
                (GREEN, "Local LLM analyst grounded on the same numbers"),
                (AMBER, "Differentiator: pre listing registers.\nFree, unit level, four day fresh"),
            ]),
            ("Risk and open decisions", [
                (AMBER, "Name spelling unverified.\nPhonetic from an audio transcript"),
                (AMBER, "Portals prohibit scraping.\nLawful route is licensed data or partnership"),
                (RED, "No closing prices and no rent,\nso no yield and no realised discount"),
                (GREY, "Budget, portfolio size and vehicle all unknown"),
            ]),
            ("Next", [
                (RED, "Confirm the spelling with Arnaud before\nanything goes in writing"),
                (AMBER, "Demo the app at the lunch"),
                (AMBER, "Tourist licence layer is built but unused"),
            ]),
        ]),
    dict(
        name="QYTOS · India transition",
        desc="Cybersecurity platform. Subcontract terminating, capacity to be replaced.",
        frames=[
            ("Snapshot", [
                (GREEN, "Qytos is the group cybersecurity platform"),
                (RED, "India subcontract is being terminated"),
                (AMBER, "Replacement capacity being hired,\nAlbania, Durana Park"),
            ]),
            ("Risk and open decisions", [
                (RED, "Why is the subcontract ending?\nSovereignty, quality, or commercial?"),
                (RED, "European sovereign cyber built by a non EU\nsubcontractor fails a procurement review"),
                (AMBER, "Subprocessor and cross border transfer control\nis the real problem, before engineering"),
                (GREY, "Cost of the transition not established"),
            ]),
            ("Next", [
                (RED, "Establish the motive. It decides\nwhether this is a compliance or a cost programme"),
                (AMBER, "Name who owns the subprocessor chain"),
            ]),
        ]),
    dict(
        name="TECH · Bartholdi Tech build out",
        desc="Standing up the group engineering unit. Hiring in progress.",
        frames=[
            ("Snapshot", [
                (GREEN, "HQ Albania, Durana Park"),
                (GREEN, "Works across the whole portfolio,\nwill own its own P&L over time"),
                (GREY, "Sourcing mainly via a Barcelona headhunter"),
            ]),
            ("State", [
                (GREEN, "Round one: Yves plus Rafael\nRound two: Travis plus Thomas"),
                (AMBER, "Three candidates interviewed,\nband 5 500 to 6 000 EUR per month"),
                (AMBER, "One cleared round one and is waiting\non a round two call"),
            ]),
            ("Risk and open decisions", [
                (RED, "No candidate has agentic or LangGraph experience.\nAll three are integration profiles"),
                (RED, "None is data native.\nThe analytical skill is not in this pipeline"),
                (AMBER, "Is the role delivery, or being trusted\nwith the analysis itself?"),
            ]),
            ("Next", [
                (AMBER, "Settle what the role actually is\nbefore making an offer"),
                (GREY, "Feedback goes in the shared channel, not privately"),
            ]),
        ]),
]


def api(method: str, path: str, **kw):
    """Retry on 5xx. A board is not immediately writable after creation: the first
    child POST returns an internal error while the backend is still provisioning it,
    and the identical call succeeds moments later."""
    for attempt in range(5):
        r = httpx.request(method, f"{API}{path}", headers=H, timeout=60, **kw)
        if r.status_code < 400:
            return r.json() if r.text else {}
        if r.status_code >= 500 and attempt < 4:
            time.sleep(2 * (attempt + 1))
            continue
        raise SystemExit(f"{method} {path} -> {r.status_code}: {r.text[:300]}")


def existing_names() -> set[str]:
    out, cursor = set(), None
    while True:
        q = {"limit": 50}
        if cursor:
            q["cursor"] = cursor
        j = api("GET", "/boards", params=q)
        out |= {b.get("name", "") for b in j.get("data", [])}
        cursor = j.get("cursor")
        if not cursor:
            return out


def build(p: dict) -> str:
    b = api("POST", "/boards", json={"name": p["name"], "description": p["desc"]})
    bid = b["id"]
    time.sleep(3)                      # let the board finish provisioning
    x = 0
    for title, notes in p["frames"]:
        rows = max(1, (len(notes) + 1) // 2)
        fw, fh = 760, max(520, 200 + rows * 250)
        api("POST", f"/boards/{bid}/frames", json={
            "data": {"format": "custom", "title": title, "type": "freeform"},
            "position": {"x": x, "y": 0},
            "geometry": {"width": fw, "height": fh}})
        for i, (colour, text) in enumerate(notes):
            col, row = i % 2, i // 2
            api("POST", f"/boards/{bid}/sticky_notes", json={
                "data": {"content": text, "shape": "square"},
                "style": {"fillColor": colour},
                "position": {"x": x - fw / 2 + 190 + col * 370,
                             "y": -fh / 2 + 190 + row * 250},
                "geometry": {"width": 320}})
        x += fw + 90
    return b.get("viewLink", bid)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        for p in PROJECTS:
            n = sum(len(f[1]) for f in p["frames"])
            print(f"  {p['name']:<44} {len(p['frames'])} frames, {n} notes")
        return 0
    have = existing_names()
    for p in PROJECTS:
        if p["name"] in have:
            print(f"  skip (exists)  {p['name']}")
            continue
        try:
            link = build(p)
            print(f"  created        {p['name']}\n                 {link}")
        except SystemExit as e:
            print(f"  FAILED         {p['name']}: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
