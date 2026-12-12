"""
Sync annotation samples with the shared Google Sheet through its Apps Script web app (pipeline/sheet_webapp.gs; setup
is in that file's header). Needs MISNOMER_SHEET_URL (the web app's /exec URL) and MISNOMER_SHEET_SECRET in the
environment; keep both out of git.

    push    write an annotator's labels_<who>.csv from a sample to a tab, with the label checkboxes and drop-downs.
            Refuses to replace a tab that already has labels unless --force.
    pull    read a tab back and merge its labels into the sample's labels_<who>.jsonl (as --import-csv does);
            the downloaded copy is kept as sheet_tab_<who>_<time>.csv in the sample folder.
    sync    both ways (the labelling page's Sync button): take label cells edited in the Sheet since the last push,
            then push the merged local labels back. "Edited in the Sheet" = differs from sheet_snapshot_<who>.json,
            the label cells as last pushed, so edits on either side survive.

    .venv/bin/python pipeline/sheet_sync.py push --who dillon --tab dillon_v2       # latest sample
    .venv/bin/python pipeline/sheet_sync.py push --who gus --tab gus_v2
    .venv/bin/python pipeline/sheet_sync.py pull --who dillon --tab dillon_v2
    .venv/bin/python pipeline/sheet_sync.py sync --who dillon --tab dillon_v2
    .venv/bin/python pipeline/sheet_sync.py push --who dillon --tab dillon_v2 --sample generated_data_phase_2/05_annotations/<sample>
"""
import argparse
import csv
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotation_server as A   # noqa: E402

SKIP_COLS = {"other_facts"}   # long and clipped in the Sheet anyway; the labelling page shows them


def call(payload: dict) -> dict:
    url, secret = os.environ.get("MISNOMER_SHEET_URL"), os.environ.get("MISNOMER_SHEET_SECRET")
    if not url or not secret:
        raise RuntimeError("set MISNOMER_SHEET_URL and MISNOMER_SHEET_SECRET (see pipeline/sheet_webapp.gs)")
    body = json.dumps({"secret": secret, **payload}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:   # Apps Script answers with a redirect; urllib follows it
        text = r.read().decode()
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"the web app did not answer with JSON (is the deployment's access 'Anyone'?): {text[:300]}")
    if not out.get("ok"):
        raise RuntimeError(f"web app error: {out.get('error')}")
    return out


def layout() -> dict:
    return {"labelCols": A.LABEL_COLS, "checks": list(A.CHECKS) + A.FLAGS, "choices": A.CHOICES, "widths": A.SHEET_WIDTHS,
            "bands": [[a, b, list(c)] for a, b, c in A.SHEET_BANDS], "frozenCols": 4, "hidden": ["hl"],
            "clip": [], "big": ["reply"]}


def norm(col: str, v: str) -> str:
    """A label cell as text to compare: checkboxes as yes / '' (unchecked, blank and 'no' are the same)."""
    v = (v or "").strip()
    if col in A.CHECKS or col in A.FLAGS:
        return "yes" if A.truthy(v) else ""
    return v


def label_cells(rows: list) -> dict:
    """{reply_id: {label column: normalised value}} from a header-first table."""
    h = rows[0]
    if "reply_id" not in h:
        raise RuntimeError("the tab has no reply_id column")
    cols = [c for c in A.LABEL_COLS if c in h]
    return {r[h.index("reply_id")]: {c: norm(c, r[h.index(c)] if h.index(c) < len(r) else "") for c in cols}
            for r in rows[1:] if len(r) > h.index("reply_id") and r[h.index("reply_id")]}


def push(sample: Path, who: str, tab: str, force: bool) -> int:
    path = sample / f"labels_{who}.csv"
    if not path.exists():
        raise RuntimeError(f"no {path}: start the labelling page once (annotation_server.py) or check --who")
    rows = list(csv.reader(path.open(encoding="utf-8-sig")))
    keep = [j for j, c in enumerate(rows[0]) if c not in SKIP_COLS]
    rows = [[r[j] if j < len(r) else "" for j in keep] for r in rows]
    out = call({"action": "push", "tab": tab, "rows": rows, "layout": layout(), "force": force})
    (sample / f"sheet_snapshot_{who}.json").write_text(json.dumps({"tab": tab, "cells": label_cells(rows)}))
    print(f"pushed {out['rows']} rows x {out['cols']} columns from {path} to tab {tab}")
    return out["rows"]


def sync(sample: Path, who: str, tab: str) -> dict:
    """Sheet edits since the last push -> local labels; then local labels -> the tab. Returns counts."""
    snap_path = sample / f"sheet_snapshot_{who}.json"
    snap = json.loads(snap_path.read_text()) if snap_path.exists() else {"tab": tab, "cells": {}}
    if snap.get("tab") != tab:
        raise RuntimeError(f"{snap_path.name} is for tab {snap.get('tab')}, not {tab}")
    sheet = label_cells(call({"action": "pull", "tab": tab})["rows"])
    local_rows = list(csv.reader((sample / f"labels_{who}.csv").open(encoding="utf-8-sig")))
    local, h = label_cells(local_rows), local_rows[0]
    edits = {rid: {c: v for c, v in cells.items() if v != snap["cells"].get(rid, {}).get(c, "")}
             for rid, cells in sheet.items() if rid in local}
    edits = {rid: e for rid, e in edits.items() if e}
    n_cells = sum(len(e) for e in edits.values())
    if edits:   # a CSV of the local labels with the Sheet's edited cells laid over them, read in as --import-csv does
        tmp = sample / f"sheet_edits_{who}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
        cols = ["reply_id"] + [c for c in A.LABEL_COLS if c in h]
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for rid, e in edits.items():
                w.writerow([rid] + [e.get(c, local[rid].get(c, "")) for c in cols[1:]])
        A.import_csv(sample, who, tmp)
    rows = push(sample, who, tab, force=True)
    return {"from_sheet_rows": len(edits), "from_sheet_cells": n_cells, "pushed_rows": rows}


def pull(sample: Path, who: str, tab: str):
    rows = call({"action": "pull", "tab": tab})["rows"]
    dest = sample / f"sheet_tab_{who}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    with dest.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"pulled {len(rows) - 1} rows from tab {tab} -> {dest}")
    A.import_csv(sample, who, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "pull", "sync"])
    ap.add_argument("--who", required=True, help="annotator (labels_<who>.csv / .jsonl)")
    ap.add_argument("--tab", required=True, help="Sheet tab, e.g. dillon_v2")
    ap.add_argument("--sample", type=Path, default=None, help="sample folder (default: latest in 05_annotations)")
    ap.add_argument("--force", action="store_true", help="push: replace a tab that already has labels")
    a = ap.parse_args()
    sample = a.sample or A.latest(A.ANNOT_DIR)
    try:
        if a.action == "push":
            push(sample, a.who, a.tab, a.force)
        elif a.action == "pull":
            pull(sample, a.who, a.tab)
        else:
            print(sync(sample, a.who, a.tab))
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
