#!/usr/bin/env python3
"""
Step 2: how often each person's article is read, per language Wikipedia, per month.

For each month, downloads Wikimedia's monthly "pageview complete" dump (human
traffic only, the -user file, ~6 GB), streams it through bz2, keeps only rows
for our Wikipedias (common.WIKIS) whose title is a person's article from step 1,
sums the access methods (desktop / mobile-web / mobile-app), and writes

  pageviews/<YYYYMM>.parquet          wiki, title, views
  pageviews/_byid_<YYYYMM>.parquet    en only: wiki, title, row_title, views -- rows whose title is
                                      not a person article today but whose page id is (see below)
  pageviews/_stats_<YYYYMM>.json      per-wiki row counts and match rates

Renamed articles. Titles come from today's Wikidata, so an English article renamed since the window
had its views under its old title. The dumps also carry a page id, which survives renames, so before
the months the script builds pageviews/page_ids_en.parquet (title, page_id of today's person articles)
from the current enwiki page table dump (~2.4 GB, deleted after) and files id-only matches separately
in _byid_. They are kept apart, not added, until it is checked that they are renames and not
redirects (03_build_tables.py --add-renamed adds them). _stats_ counts how often the row's page id
agrees with today's id for the same title, which checks the page id itself.

then deletes the raw dump (unless --keep-raw). Months already written are
skipped, and interrupted downloads resume where they stopped.

Needs step 1's wikidata/sitelinks_<wiki>.parquet. Free, no GPU. Wikimedia
throttles parallel downloads per IP, so more than 2-3 workers rarely helps.

Usage:
    python pipeline/02_pageviews.py --months 3          # quick first pass
    python pipeline/02_pageviews.py                     # last 12 published months
    python pipeline/02_pageviews.py --workers 3 --end 2024-12      # the 2024 window
    python pipeline/02_pageviews.py --test-mb 60        # smoke test on the first 60 MB of one dump
"""

from __future__ import annotations

import argparse
import bz2
import datetime as dt
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # common.py, paths.py
from common import USER_AGENT, WIKIS, title_key
from paths import PAGEVIEWS_DIR, RAW_DIR, WIKIDATA_DIR

DUMP_URL = ("https://dumps.wikimedia.org/other/pageview_complete/monthly/"
            "{y}/{y}-{m:02d}/pageviews-{y}{m:02d}-user.bz2")
PAGE_DUMP_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-page.sql.gz"
PAGE_IDS = PAGEVIEWS_DIR / "page_ids_en.parquet"
CHUNK = 8 << 20

_titles: dict[str, set[str]] = {}
_ids: dict[int, str] = {}


def month_url(ym):
    return DUMP_URL.format(y=ym[0], m=ym[1])


def prev_month(ym):
    y, m = ym
    return (y - 1, 12) if m == 1 else (y, m - 1)


def latest_published(session):
    ym = prev_month((dt.date.today().year, dt.date.today().month))
    for _ in range(4):
        if session.head(month_url(ym), timeout=30).status_code == 200:
            return ym
        ym = prev_month(ym)
    sys.exit("could not find a published monthly dump in the last 4 months")


def load_titles(strict=True):
    titles = {}
    for w in WIKIS:
        path = WIKIDATA_DIR / f"sitelinks_{w}.parquet"
        if not path.exists():
            if strict:
                sys.exit(f"missing {path} -- run 01_wikidata_people.py first")
            titles[w] = set()
            continue
        titles[w] = set(map(title_key, pd.read_parquet(path, columns=["title"])["title"]))
    return titles


def load_ids():
    """page id -> title of today's English person articles ({} if the table was not built)."""
    if not PAGE_IDS.exists():
        return {}
    df = pd.read_parquet(PAGE_IDS)
    return dict(zip(df.page_id.astype(int), df.title))


def init_worker(lock):
    tqdm.set_lock(lock)
    global _titles, _ids
    _titles = load_titles()
    _ids = load_ids()


# ---------------------------------------------------------------- page ids (renames)

_ROW = re.compile(rb"^\((\d+),(-?\d+),'((?:[^'\\]|\\.)*)',(\d),")


def build_page_ids(keep_raw):
    """Today's enwiki page table -> page_ids_en.parquet for the English person articles."""
    import gzip
    titles = load_titles()["en"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw = RAW_DIR / "enwiki-latest-page.sql.gz"
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    modified = session.head(PAGE_DUMP_URL, timeout=60).headers.get("Last-Modified", "")
    download(PAGE_DUMP_URL, raw, 0, "enwiki page table")
    rows, seen = [], 0
    with open(raw, "rb") as f, gzip.open(f) as g, \
            tqdm(total=raw.stat().st_size, unit="B", unit_scale=True, unit_divisor=1024, desc="page table parse") as bar:
        last = 0
        for line in g:
            m = _ROW.match(line)
            if m and m[2] == b"0" and m[4] == b"0":       # main namespace, not a redirect
                seen += 1
                t = re.sub(rb"\\(.)", rb"\1", m[3]).decode("utf-8", "replace")
                if t in titles:
                    rows.append((t, int(m[1])))
            if (pos := f.tell()) - last > CHUNK:
                bar.update(pos - last)
                last = pos
        bar.update(f.tell() - last)
    df = pd.DataFrame(rows, columns=["title", "page_id"]).drop_duplicates("title")
    PAGEVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PAGE_IDS, index=False)
    (PAGEVIEWS_DIR / "_page_ids_en.json").write_text(json.dumps({
        "source": PAGE_DUMP_URL, "last_modified": modified, "articles_in_dump": seen,
        "person_titles": len(titles), "person_titles_with_id": len(df)}, indent=2))
    print(f"page ids : {len(df):,} of {len(titles):,} English person articles ({len(df) / len(titles):.1%}), "
          f"dump of {modified}")
    if not keep_raw:
        raw.unlink()


# ---------------------------------------------------------------- download

def download(url, dest, pos, label, max_bytes=None):
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    total = int(session.head(url, timeout=60).headers["Content-Length"])
    if max_bytes:
        total = min(total, max_bytes)
    if dest.exists() and dest.stat().st_size == total:
        return dest
    part = dest.with_name(dest.name + ".part")
    bar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
               desc=f"{label} download", position=pos, leave=False)
    for attempt in range(20):
        have = part.stat().st_size if part.exists() else 0
        bar.n = have
        bar.refresh()
        if have >= total:
            break
        try:
            hdr = {"Range": f"bytes={have}-{total - 1}"}
            with session.get(url, headers=hdr, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "ab") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
        except (requests.RequestException, OSError) as e:
            tqdm.write(f"  {label}: download interrupted ({e.__class__.__name__}), resuming")
            time.sleep(min(60, 5 * (attempt + 1)))
    bar.close()
    if part.stat().st_size < total:
        raise RuntimeError(f"{label}: download incomplete after retries")
    part.rename(dest)
    return dest


# ---------------------------------------------------------------- filter

def filter_dump(path, titles, pos, label, allow_truncated=False, ids=None):
    """Stream the bz2 dump; return ({(wiki, title): views}, {(title, row_title): views} for en id-only
    matches, stats)."""
    ids = ids or {}
    codes = {f"{w}.wikipedia".encode(): w for w in WIKIS}
    starts = tuple(c + b" " for c in codes)
    needles = tuple(b"\n" + s for s in starts)  # cheap skip for chunks with none of our wikis
    counts, byid = defaultdict(int), defaultdict(int)
    stats = {w: {"rows": 0, "matched_rows": 0, "views_all": 0, "views_matched": 0} for w in WIKIS}
    stats["en"].update({"id_agree": 0, "id_differs": 0, "id_missing": 0, "byid_rows": 0, "byid_views": 0})

    def handle(line):
        if not line.startswith(starts):
            return
        parts = line.split(b" ")
        try:
            w = codes[parts[0]]
            v = int(parts[-2])  # rows have 5 or 6 columns; the monthly total is always second to last
        except (KeyError, ValueError, IndexError):
            return
        st = stats[w]
        st["rows"] += 1
        st["views_all"] += v
        title = parts[1].decode("utf-8", "replace")
        pid = int(parts[2]) if w == "en" and ids and len(parts) == 6 and parts[2].isdigit() else None
        if title in titles[w]:
            counts[(w, title)] += v
            st["matched_rows"] += 1
            st["views_matched"] += v
            if w == "en" and ids:
                k = "id_missing" if pid is None else "id_agree" if ids.get(pid) == title else "id_differs"
                st[k] += 1
        elif pid is not None and pid in ids:
            byid[(ids[pid], title)] += v
            st["byid_rows"] += 1
            st["byid_views"] += v

    size = path.stat().st_size
    dec = bz2.BZ2Decompressor()
    rest = b""
    bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024,
               desc=f"{label} filter  ", position=pos, leave=False)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            bar.update(len(chunk))
            out, data = [], chunk
            try:
                while data:
                    out.append(dec.decompress(data))
                    if dec.eof:  # multi-stream file: start a fresh decompressor on the remainder
                        data = dec.unused_data
                        dec = bz2.BZ2Decompressor()
                    else:
                        data = b""
            except (OSError, EOFError):
                if not allow_truncated:
                    raise
                break
            buf = rest + b"".join(out)
            cut = buf.rfind(b"\n")
            if cut < 0:
                rest = buf
                continue
            block, rest = buf[:cut], buf[cut + 1:]
            if not block.startswith(starts) and not any(n in block for n in needles):
                continue
            for line in block.split(b"\n"):
                handle(line)
    if rest:
        handle(rest)
    bar.close()
    return counts, byid, stats


def to_frame(counts):
    return pd.DataFrame([(w, t, v) for (w, t), v in counts.items()], columns=["wiki", "title", "views"])


def print_stats(label, stats, titles):
    for w in WIKIS:
        s = stats[w]
        if s["rows"]:
            tqdm.write(f"  {label} {w}: {s['rows']:>11,} rows, {s['matched_rows']:>9,} person rows "
                       f"(of {len(titles[w]):,} person articles), "
                       f"{s['views_matched'] / max(1, s['views_all']):.1%} of views")
            if "byid_rows" in s and s["matched_rows"]:
                tqdm.write(f"  {label} {w}: page id agrees on {s['id_agree'] / s['matched_rows']:.1%} of person rows "
                           f"(differs {s['id_differs']:,}, missing {s['id_missing']:,}); id-only rows "
                           f"{s['byid_rows']:,} with {s['byid_views'] / max(1, s['views_matched']):.2%} extra views")


# ---------------------------------------------------------------- per month

def process_month(ym, slot_queue, keep_raw):
    pos = slot_queue.get()
    label = f"{ym[0]}-{ym[1]:02d}"
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw = RAW_DIR / f"pageviews-{ym[0]}{ym[1]:02d}-user.bz2"
        download(month_url(ym), raw, pos, label)
        counts, byid, stats = filter_dump(raw, _titles, pos, label, ids=_ids)
        out = PAGEVIEWS_DIR / f"{ym[0]}{ym[1]:02d}.parquet"
        pd.DataFrame([("en", t, r, v) for (t, r), v in byid.items()], columns=["wiki", "title", "row_title", "views"]) \
            .to_parquet(PAGEVIEWS_DIR / f"_byid_{ym[0]}{ym[1]:02d}.parquet", index=False)
        to_frame(counts).to_parquet(out.with_suffix(".tmp"), index=False)
        out.with_suffix(".tmp").rename(out)
        (PAGEVIEWS_DIR / f"_stats_{ym[0]}{ym[1]:02d}.json").write_text(json.dumps(stats, indent=2))
        if not keep_raw:
            raw.unlink()
        return label, stats
    finally:
        slot_queue.put(pos)


def run_test(mb, end):
    titles = load_titles(strict=False)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw = RAW_DIR / f"test_first_{mb}MB.bz2"
    label = f"{end[0]}-{end[1]:02d} (first {mb} MB)"
    download(month_url(end), raw, 0, label, max_bytes=mb << 20)
    counts, _, stats = filter_dump(raw, titles, 0, label, allow_truncated=True)
    print_stats(label, stats, titles)
    df = to_frame(counts)
    print(df.sort_values("views", ascending=False).head(10).to_string(index=False))
    print(f"(test only: nothing written to {PAGEVIEWS_DIR}; delete {raw} when done)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", type=int, default=12, help="number of months ending at --end")
    ap.add_argument("--end", help="last month, YYYY-MM (default: latest published)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep-raw", action="store_true", help="keep the downloaded dumps in raw/")
    ap.add_argument("--test-mb", type=int, help="smoke test on the first N MB of the --end dump; writes nothing")
    ap.add_argument("--no-page-ids", action="store_true", help="skip the enwiki page id table (no rename recovery)")
    args = ap.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    end = tuple(map(int, args.end.split("-"))) if args.end else latest_published(session)

    if args.test_mb:
        return run_test(args.test_mb, end)

    months = [end]
    while len(months) < args.months:
        months.append(prev_month(months[-1]))
    months.reverse()
    PAGEVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [ym for ym in months if not (PAGEVIEWS_DIR / f"{ym[0]}{ym[1]:02d}.parquet").exists()]
    print(f"Months   : {months[0][0]}-{months[0][1]:02d} .. {end[0]}-{end[1]:02d} "
          f"({len(todo)} to do, {len(months) - len(todo)} already done)")
    print(f"Workers  : {args.workers}   raw dumps in {RAW_DIR}" + ("" if args.keep_raw else " (deleted after filtering)"))
    if not todo:
        return
    if not args.no_page_ids and not PAGE_IDS.exists():
        build_page_ids(args.keep_raw)

    titles = load_titles()  # only for the stats printout; workers load their own copy
    lock = mp.RLock()
    tqdm.set_lock(lock)
    with mp.Manager() as mgr:
        slots = mgr.Queue()
        for i in range(args.workers):
            slots.put(i + 1)
        overall = tqdm(total=len(todo), desc="months", unit="month", position=0)
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(lock,)) as pool:
            futures = [pool.submit(process_month, ym, slots, args.keep_raw) for ym in todo]
            for fut in as_completed(futures):
                label, stats = fut.result()
                overall.update(1)
                tqdm.write(f"{label} done")
                print_stats(label, stats, titles)
        overall.close()
    print("Done.")


if __name__ == "__main__":
    main()
