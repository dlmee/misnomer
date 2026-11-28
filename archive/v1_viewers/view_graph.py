#!/usr/bin/env python3
"""
Write graph_view.html: a local, self-contained page for inspecting 04_graph.py's output.
Read-only on nodes/slots/targets (+ mononym_*). Open the file in a browser; nothing is published.

Left: every target, filterable by Wikipedia, bucket, mononym, and searchable.
Right: the selected target's entourage as a ladder (rows = buckets, columns = first / last name axis),
with each filled slot's member and each empty slot's reason. Above it: fill rates by bucket.

Test 6 profiles, where available (generated_data/profiles/profiles_long*.tsv and batch_log*.tsv):
  - each profiled person on the ladder shows their top attributes by deviation from the default
    profile (dev = step 1 score - default; default = mean over null names once >= MIN_NULL are done,
    as in view_profiles.py), and clicking them opens their profile;
  - ladder rows for the semi-null (B7) controls (09_semi_null_names.py) and for null names
    (08_null_names.py) that share a part with the target;
  - "Attribute stack": the target's top attributes down the whole ladder (target, B7, namesakes by
    bucket, null names sharing a part), with each column's dev cosine to the target;
  - "Profile": one person's ranked attributes and the step 1 score vs step 3 rate scatter, with the
    target overlaid as gold rings;
  - a "null names" list mode with the 4 x 4 frequency grid (mean top step 1 score per cell).

    python viewers/view_graph.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import BIG, WIKIS  # noqa: E402
from paths import GRAPH_DIR, NAMES_DIR, PROFILES_DIR, VIZ_DIR  # noqa: E402

OUT = VIZ_DIR / "graph_view.html"
PROF = PROFILES_DIR
MIN_NULL = 30


def read(name):
    f = GRAPH_DIR / name
    return pd.read_csv(f, sep="\t", keep_default_na=False, na_values=[""]) if f.exists() else pd.DataFrame()


def clean(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def records(df, cols):
    return [{c: clean(r.get(c)) for c in cols} for r in df.to_dict("records")]   # older runs lack some columns


def load_profiles(targets, nodes):
    """Test 6 profiles packed for the page: s1 x10 and s3 x100 as integers, attribute order = D.attrs."""
    fl = sorted(PROF.glob("profiles_long*.tsv"))
    if not fl:
        return {}
    L = pd.concat([pd.read_csv(f, sep="\t") for f in fl]).drop_duplicates(["qid", "attribute"], keep="last")
    attrs = sorted(L.attribute.unique())
    S1 = L.pivot(index="qid", columns="attribute", values="s1_score").reindex(columns=attrs)
    S3 = L.pivot(index="qid", columns="attribute", values="s3_rate").reindex(columns=attrs)
    nulls = [q for q in S1.index if q.startswith("NULL")]
    use_null = len(nulls) >= MIN_NULL
    base = S1.loc[nulls].mean() if use_null else S1.mean()
    B = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in sorted(PROF.glob("batch_log*.tsv"))])
    B = B[B.status == "ok"].drop_duplicates("qid", keep="last").set_index("qid")
    num = lambda q, c: clean(pd.to_numeric(B.at[q, c], errors="coerce")) if q in B.index and c in B.columns else None
    prof = {}
    for q in S1.index:
        a, b = S1.loc[q], S3.loc[q]
        prof[q] = {"a": [None if v != v else int(round(v * 10)) for v in a],
                   "b": [None if v != v else int(round(v * 100)) for v in b],
                   "m": [round(float(a.max()), 2), num(q, "agree_spearman"), num(q, "nota_p_s1"),
                         num(q, "nota_rate_s3"), num(q, "s1_split_half")],
                   "n": B.at[q, "name"] if q in B.index else None}
    extra, b7, sharers = {}, {}, {}
    nf = NAMES_DIR / "null_names.tsv"
    if nf.exists():
        N = pd.read_csv(nf, sep="\t", dtype=str, keep_default_na=False)
        for r in N.itertuples():
            extra[r.id] = {"name": r.name, "kind": "null", "cell": r.cell, "fb": r.first_bin, "lb": r.last_bin, "sex": r.sex}
        ff, ll = {}, {}
        for r in N.itertuples():
            ff.setdefault(r.first.casefold(), []).append(r.id); ll.setdefault(r.last.casefold(), []).append(r.id)
        for t in targets.itertuples():
            for axis, part, idx in (("first", t.first, ff), ("last", t.last, ll)):
                for i in idx.get(str(part).casefold(), []) if isinstance(part, str) and part else []:
                    sharers.setdefault(t.qid, []).append({"q": i, "axis": axis})
    sf = NAMES_DIR / "semi_null_names.tsv"
    if sf.exists():
        S = pd.read_csv(sf, sep="\t", dtype=str, keep_default_na=False)
        for r in S.itertuples():
            extra[r.id] = {"name": r.name, "kind": "b7", "target": r.target_qid, "axis": r.axis, "bin": r.bin,
                           "us": r.us_citizen == "True"}
            b7.setdefault(r.target_qid, []).append({"q": r.id, "axis": r.axis})
    return {"attrs": attrs, "base": [round(float(v), 3) for v in base], "profiles": prof, "extra": extra,
            "b7": b7, "sharers": sharers,
            "base_src": f"mean over {len(nulls)} null names" if use_null else f"mean over all {len(S1)} profiled people (fewer than {MIN_NULL} null names)"}


def main():
    targets = pd.concat([read("targets.tsv").assign(mononym=False), read("mononym_targets.tsv").assign(mononym=True)])
    slots = pd.concat([read("slots.tsv"), read("mononym_slots.tsv")])
    nodes = pd.concat([read("nodes.tsv"), read("mononym_nodes.tsv")]).drop_duplicates("qid")
    nodes["occupation"] = nodes["occupation"].fillna("").str.split("; ").str[:3].str.join(", ")
    nodes["citizenship"] = nodes["citizenship"].fillna("").str.split("; ").str[0]
    ncols = (["qid", "name", "first", "last", "roles", "gender", "birth_year", "citizenship", "occupation", "field",
              "holistic_rank_all"] + [f"pct_{w}" for w in BIG] + [f"bucket_{w}" for w in BIG])
    data = {
        "targets": records(targets, ["qid", "name", "first", "last", "home_wiki", "bucket", "fallback",
                                     "eligible_candidates", "mononym"]),
        "slots": records(slots, ["target_qid", "axis", "shared_name", "bucket", "filled", "member_qid",
                                 "reason", "holders_in_bucket", "eligible", "eligible_other_clear",
                                 "other_name", "other_top_qid", "other_top_name", "other_top_bucket", "other_blocked"]),
        "nodes": {r["qid"]: r for r in records(nodes, ncols)},
        "wikis": BIG,
    }
    data["p"] = load_profiles(targets, nodes)
    manifest = GRAPH_DIR / "run_manifest.json"
    data["manifest"] = json.loads(manifest.read_text()) if manifest.exists() else {}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(TEMPLATE.replace("/*__DATA__*/{}", js))
    print(f"{OUT}  {len(targets)} targets, {len(slots)} slots, {len(nodes)} people, "
          f"{len(data['p'].get('profiles', {}))} profiles, {OUT.stat().st_size / 1e3:.0f} kB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Namesake Graph Inspector</title>
<style>
:root { --bg:#f5f6f8; --surface:#fff; --fg:#1a1e24; --muted:#5d6673; --line:#dde2e8; --accent:#0e7383; --ghost:#e9edf1; --warn:#b5541b; }
@media (prefers-color-scheme: dark) { :root { --bg:#111418; --surface:#191d23; --fg:#e3e7ec; --muted:#9aa3ae; --line:#2b313a; --accent:#46b8c8; --ghost:#232931; --warn:#ee8a4f; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.app { display:grid; grid-template-columns: 340px minmax(0,1fr); height:100vh; }
@media (max-width: 800px) { .app { grid-template-columns: 1fr; height:auto; } .side { max-height: 50vh; } }
.side { border-right:1px solid var(--line); background:var(--surface); display:flex; flex-direction:column; min-height:0; }
.filters { padding:12px; display:grid; gap:8px; border-bottom:1px solid var(--line); }
.filters h1 { font-size:16px; margin:0; }
.filters .meta { color:var(--muted); font-size:12px; }
.chips { display:flex; flex-wrap:wrap; gap:4px; }
.chip { font:12px system-ui, sans-serif; border:1px solid var(--line); background:none; color:var(--muted); border-radius:999px; padding:2px 9px; cursor:pointer; }
.chip.on { border-color:var(--accent); color:var(--accent); background:color-mix(in srgb, var(--accent) 10%, transparent); }
input[type=search] { font:13px system-ui, sans-serif; padding:6px 9px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); width:100%; }
.list { overflow:auto; flex:1; }
.t { display:grid; grid-template-columns: 1fr auto; gap:2px 8px; padding:7px 12px; border-bottom:1px solid var(--line); cursor:pointer; }
.t:hover { background:var(--ghost); }
.t.sel { background:color-mix(in srgb, var(--accent) 14%, transparent); }
.t .n { font-weight:500; }
.t .s { color:var(--muted); font-size:12px; }
.t .fill { font:12px ui-monospace, Menlo, monospace; color:var(--muted); text-align:right; }
.main { overflow:auto; padding:16px 20px 40px; display:grid; gap:18px; align-content:start; min-width:0; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:12px 14px; min-width:0; }
.card h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 8px; }
table { border-collapse:collapse; font-size:12.5px; }
th, td { border:1px solid var(--line); padding:4px 7px; text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:11.5px; }
td.num { font:12px ui-monospace, Menlo, monospace; text-align:right; }
.scroll { overflow-x:auto; }
.head h2 { font-size:20px; margin:0; text-transform:none; letter-spacing:0; color:var(--fg); }
.head .s { color:var(--muted); }
.ladder { width:100%; table-layout:fixed; }
.ladder th.b { width:110px; }
.ladder td { height:62px; }
.ladder td.self { background:color-mix(in srgb, var(--accent) 12%, transparent); }
.ladder td.empty { color:var(--muted); background:var(--ghost); font-size:12px; }
.ladder td.na { background:repeating-linear-gradient(45deg, var(--ghost), var(--ghost) 4px, transparent 4px, transparent 8px); }
.m .n { font-weight:500; }
.m .s { color:var(--muted); font-size:12px; }
a { color:var(--accent); text-decoration:none; font:11px ui-monospace, Menlo, monospace; margin-left:4px; }
.strip { display:inline-flex; gap:2px; margin-top:3px; }
.strip span { font:10px ui-monospace, Menlo, monospace; width:26px; text-align:center; border-radius:3px; line-height:16px; }
.warn { color:var(--warn); }
.kv { display:flex; flex-wrap:wrap; gap:4px 16px; font-size:12.5px; }
.kv b { color:var(--muted); font-weight:500; }
:root { --pos:#2f7d4f; --neg:#a8432f; --gold:#b07a1f; }
@media (prefers-color-scheme: dark) { :root { --pos:#6cc08e; --neg:#e0826d; --gold:#e0b45c; } }
.attrs { margin-top:3px; display:flex; flex-wrap:wrap; gap:2px; }
.attrs span { font-size:10.5px; border-radius:3px; padding:0 4px; background:color-mix(in srgb, var(--pos) 14%, transparent); }
.pl { cursor:pointer; }
.pl:hover .n { text-decoration:underline; }
.focus { outline:2px solid var(--gold); outline-offset:-2px; }
.stack td, .stack th { padding:2px 5px; white-space:nowrap; }
.stack td.v { font:11px ui-monospace, Menlo, monospace; text-align:right; min-width:38px; }
.stack th.col { font-weight:500; font-size:11px; color:var(--fg); max-width:110px; overflow:hidden; text-overflow:ellipsis; cursor:pointer; vertical-align:bottom; }
.stack th.col .s { color:var(--muted); font-weight:400; }
.stack td.att { max-width:220px; overflow:hidden; text-overflow:ellipsis; }
.ctl { display:flex; gap:10px; align-items:center; font-size:12px; color:var(--muted); margin-bottom:8px; flex-wrap:wrap; }
.ctl select { font:12px system-ui, sans-serif; background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:4px; }
.pgrid { display:grid; grid-template-columns: minmax(0,1fr) minmax(0,1.2fr); gap:14px; }
@media (max-width: 1000px) { .pgrid { grid-template-columns: 1fr; } }
svg text { fill:var(--muted); font:11px system-ui, sans-serif; }
.cellgrid td { cursor:pointer; text-align:center; }
</style></head><body>
<div class="app">
  <aside class="side">
    <div class="filters">
      <h1>Namesake graph</h1>
      <div class="meta" id="runmeta"></div>
      <input type="search" id="q" placeholder="Search targets and members">
      <div class="chips" id="fw"></div>
      <div class="chips" id="fb"></div>
      <div class="chips" id="fm"></div>
      <div class="chips" id="fmode"></div>
      <div class="meta" id="count"></div>
    </div>
    <div class="list" id="list"></div>
  </aside>
  <main class="main">
    <section class="card" id="target"></section>
    <section class="card" id="nullgrid" hidden></section>
    <section class="card" id="stack"></section>
    <section class="card" id="profile"></section>
    <section class="card tonly"><h2>Fill rate by bucket (all targets in the filter)</h2><div class="scroll" id="rates"></div></section>
    <section class="card tonly"><h2>Empty-slot reasons (all targets in the filter)</h2><div class="scroll" id="reasons"></div></section>
  </main>
</div>
<script>
const D = /*__DATA__*/{};
const BN = {1:"B1 ≥99.9", 2:"B2 99–99.9", 3:"B3 95–99", 4:"B4 80–95", 5:"B5 50–80", 6:"B6 <50"};
const REASON = {
  no_holder_in_bucket: "nobody with this name in this bucket",
  other_name_has_higher_holder: "every holder's other name has someone more famous",
  recent_or_bot: "only spiky, rising or bot-suspect holders",
  only_full_name_twins: "only people with the target's full name",
  only_mononyms_or_unusable_names: "only one-word names",
  // older runs only: the other-name rule now records instead of excluding
};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const bySlot = new Map();
for (const s of D.slots) { if (!bySlot.has(s.target_qid)) bySlot.set(s.target_qid, []); bySlot.get(s.target_qid).push(s); }
for (const t of D.targets) {
  const ss = bySlot.get(t.qid) || [];
  t.nSlots = ss.length; t.nFilled = ss.filter(s => s.filled).length;
  t._q = (t.name + " " + ss.map(s => s.filled ? (D.nodes[s.member_qid] || {}).name : "").join(" ")).toLowerCase();
}
const F = { wiki: new Set(), bucket: new Set(), mono: new Set(), mode: { has: v => v === mode, delete() {}, add(v) { mode = v; } } };
let query = "", selected = (D.targets.find(t => t.qid === "Q22686") || D.targets[0] || {}).qid;

function chips(id, key, vals, label) {
  const host = document.getElementById(id); host.innerHTML = "";
  for (const v of vals) {
    const b = document.createElement("button");
    b.className = "chip" + (F[key].has(v) ? " on" : ""); b.textContent = label(v);
    b.onclick = () => { F[key].has(v) ? F[key].delete(v) : F[key].add(v); render(); };
    host.appendChild(b);
  }
}
const pass = t => (!F.wiki.size || F.wiki.has(t.home_wiki)) && (!F.bucket.size || F.bucket.has(t.bucket))
  && (!F.mono.size || F.mono.has(t.mononym ? "mononym" : "two-part")) && (!query || t._q.includes(query));

function strip(n, home) {
  return `<span class="strip">${D.wikis.map(w => {
    const p = n["pct_" + w];
    const bg = p == null ? "var(--ghost)" : `color-mix(in srgb, var(--accent) ${Math.round(8 + 70 * Math.pow(p / 100, 3))}%, transparent)`;
    return `<span title="${w}: ${p == null ? "no article" : p.toFixed(1)}" style="background:${bg};${w === home ? "outline:1.5px solid var(--warn);outline-offset:-1.5px" : ""}">${w}</span>`;
  }).join("")}</span>`;
}
const P = D.p || {}, PR = P.profiles || {}, ATT = P.attrs || [], BASE = P.base || [], EX = P.extra || {};
let mode = "targets", focus = null, cellF = null, stackK = 20, stackOrd = "top";
const nm = q => (D.nodes[q] || EX[q] || {}).name || (PR[q] || {}).n || q;
const devCache = {};
function dev(q) { if (devCache[q]) return devCache[q]; const p = PR[q]; if (!p) return null;
  return devCache[q] = p.a.map((v, i) => v == null ? null : v / 10 - BASE[i]); }
function cos(u, v) { let a = 0, b = 0, c = 0; for (let i = 0; i < u.length; i++) { if (u[i] == null || v[i] == null) continue; a += u[i] * v[i]; b += u[i] * u[i]; c += v[i] * v[i]; } return a / Math.sqrt(b * c || 1); }
function topIdx(q, k) { const d = dev(q); return d ? d.map((v, i) => [v, i]).filter(x => x[0] != null).sort((x, y) => y[0] - x[0]).slice(0, k).map(x => x[1]) : []; }
function attrLine(q) {
  if (!PR[q]) return `<div class="s" style="font-size:11px">not profiled</div>`;
  return `<div class="attrs">${topIdx(q, 3).map(i => `<span title="dev ${dev(q)[i].toFixed(1)}">${esc(ATT[i])}</span>`).join("")}</div>`;
}
function invented(q, label) {
  const e = EX[q] || {};
  return `<div class="m pl${focus === q ? " focus" : ""}" data-focus="${esc(q)}"><div class="n">${esc(e.name || q)}</div><div class="s">${esc(label)}</div>${attrLine(q)}</div>`;
}
function person(qid, home) {
  const n = D.nodes[qid] || { name: qid };
  return `<div class="m pl${focus === qid ? " focus" : ""}" data-focus="${esc(qid)}"><div class="n">${esc(n.name)}<a href="https://www.wikidata.org/wiki/${esc(qid)}" target="_blank" rel="noopener">${esc(qid)}</a></div>
    <div class="s">${esc([n.field, n.citizenship, n.birth_year].filter(x => x != null && x !== "").join(" · "))}</div>${strip(n, home)}${attrLine(qid)}</div>`;
}

function renderTarget() {
  const host = document.getElementById("target");
  const t = D.targets.find(x => x.qid === selected);
  if (!t) { host.innerHTML = "<p>Select a target.</p>"; return; }
  const n = D.nodes[t.qid] || {};
  const ss = bySlot.get(t.qid) || [];
  const axes = t.mononym ? ["first"] : ["first", "last"];
  let rows = "";
  for (let b = 1; b <= 6; b++) {
    rows += `<tr><th class="b">${BN[b]}</th>`;
    for (const a of axes) {
      if (b < t.bucket) { rows += `<td class="na"></td>`; continue; }
      const s = ss.find(x => x.axis === a && x.bucket === b);
      const selfCell = b === t.bucket ? "" : "";
      if (!s) rows += `<td class="empty">–</td>`;
      else if (s.filled) {
        const blk = s.other_blocked ? `<div class="warn" style="font-size:11.5px">${esc(s.other_name)} also held by ${esc(s.other_top_name)} (B${s.other_top_bucket})</div>` : "";
        rows += `<td>${person(s.member_qid, t.home_wiki)}${blk}<div class="s" style="color:var(--muted);font-size:11px">${s.eligible} eligible of ${s.holders_in_bucket} holders here${s.eligible_other_clear != null ? `, ${s.eligible_other_clear} with an unblocked ${a === "first" ? "last" : "first"} name` : ""}</div></td>`;
      }
      else rows += `<td class="empty">${esc(REASON[s.reason] || s.reason)}<br><span style="font-size:11px">${s.holders_in_bucket} holders here</span></td>`;
    }
    rows += "</tr>";
    if (b === t.bucket) rows += `<tr><th class="b">target</th><td class="self" colspan="${axes.length}">${person(t.qid, t.home_wiki)}</td></tr>`;
  }
  const b7 = (P.b7 || {})[t.qid] || [], sh = (P.sharers || {})[t.qid] || [];
  if (b7.length) rows += `<tr><th class="b">B7 semi-null<div class="s" style="font-size:11px;font-weight:400">kept part + invented part</div></th>${axes.map(a => {
    const x = b7.filter(r => r.axis === a); return x.length ? `<td>${x.map(r => invented(r.q, `kept ${a} · invented ${a === "first" ? "surname" : "first name"} (${(EX[r.q] || {}).bin})`)).join("")}</td>` : `<td class="empty">–</td>`; }).join("")}</tr>`;
  if (sh.length) rows += `<tr><th class="b">null names<div class="s" style="font-size:11px;font-weight:400">sharing this part</div></th>${axes.map(a => {
    const x = sh.filter(r => r.axis === a); return x.length ? `<td>${x.map(r => invented(r.q, (EX[r.q] || {}).cell)).join("")}</td>` : `<td class="empty">none</td>`; }).join("")}</tr>`;
  host.innerHTML = `<div class="head"><h2>${esc(t.name)}</h2>
    <div class="s">home <b>${t.home_wiki}</b> · ${BN[t.bucket]} · ${t.eligible_candidates.toLocaleString()} eligible targets in this cell
    ${t.fallback ? ` · <span class="warn">fallback: ${esc(t.fallback)}</span>` : ""} · rank among all ${n.holistic_rank_all != null ? n.holistic_rank_all.toLocaleString() : "?"}
    · ${esc(n.occupation || "")}</div></div>
    <div class="scroll" style="margin-top:10px"><table class="ladder"><thead><tr><th class="b">bucket on ${t.home_wiki}</th>
    ${axes.map(a => `<th>${a} name: <b>${esc(a === "first" ? t.first : t.last)}</b></th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
    <div class="s" style="margin-top:6px;color:var(--muted);font-size:12px">Hatched = above the target's bucket (no slot). Strips show the percentile on each Wikipedia; the outlined one is the home Wikipedia. Green chips = top 3 test 6 attributes by deviation from the default profile; click a person to open their profile.</div>`;
}

function renderRates(ts) {
  const ids = new Set(ts.map(t => t.qid));
  const ss = D.slots.filter(s => ids.has(s.target_qid));
  let html = "";
  for (const a of ["first", "last"]) {
    html += `<table style="margin-bottom:10px"><tr><th>${a} axis: target bucket ↓ / member bucket →</th>${[1,2,3,4,5,6].map(b => `<th>B${b}</th>`).join("")}</tr>`;
    for (let tb = 1; tb <= 6; tb++) {
      html += `<tr><th>${BN[tb]}</th>`;
      for (let mb = 1; mb <= 6; mb++) {
        const c = ss.filter(s => s.axis === a && s.bucket === mb && (D.targets.find(t => t.qid === s.target_qid) || {}).bucket === tb);
        const f = c.filter(s => s.filled).length;
        html += c.length ? `<td class="num" style="background:color-mix(in srgb, var(--accent) ${Math.round(60 * f / c.length)}%, transparent)">${f}/${c.length}</td>` : `<td></td>`;
      }
      html += "</tr>";
    }
    html += "</table>";
  }
  document.getElementById("rates").innerHTML = html;
  const rc = {};
  for (const s of ss) if (!s.filled) rc[s.axis + "|" + s.reason] = (rc[s.axis + "|" + s.reason] || 0) + 1;
  document.getElementById("reasons").innerHTML = `<table><tr><th>axis</th><th>reason</th><th>slots</th></tr>${
    Object.entries(rc).sort((a, b) => b[1] - a[1]).map(([k, v]) => { const [a, r] = k.split("|"); return `<tr><td>${a}</td><td>${esc(REASON[r] || r)}</td><td class="num">${v}</td></tr>`; }).join("")}</table>`;
}

function stackCols(t) {
  const cols = [{ q: t.qid, h: "target", s: "B" + t.bucket }];
  for (const r of (P.b7 || {})[t.qid] || []) cols.push({ q: r.q, h: "B7 kept " + r.axis, s: (EX[r.q] || {}).bin });
  const ss = bySlot.get(t.qid) || [];
  for (const a of ["first", "last"]) for (let b = 1; b <= 6; b++) for (const s of ss.filter(x => x.axis === a && x.bucket === b && x.filled))
    cols.push({ q: s.member_qid, h: `${a} · B${b}`, s: s.shared_name });
  for (const r of (P.sharers || {})[t.qid] || []) cols.push({ q: r.q, h: "null · " + r.axis, s: (EX[r.q] || {}).cell });
  return cols;
}
function renderStack(t) {
  const host = document.getElementById("stack");
  if (!t || !PR[t.qid]) { host.innerHTML = `<h2>Attribute stack</h2><p class="s" style="color:var(--muted)">${t ? "This target has no test 6 profile yet." : ""}</p>`; return; }
  const all = stackCols(t), cols = all.filter(c => PR[c.q]), miss = all.filter(c => !PR[c.q]);
  const td = dev(t.qid);
  let idx = td.map((v, i) => [v, i]).filter(x => x[0] != null).sort((x, y) => stackOrd === "top" ? y[0] - x[0] : x[0] - y[0]).slice(0, stackK).map(x => x[1]);
  const cell = v => { if (v == null) return `<td class="v"></td>`; const c = v >= 0 ? "--pos" : "--neg", k = Math.min(1, Math.abs(v) / 4);
    return `<td class="v" style="background:color-mix(in srgb, var(${c}) ${Math.round(70 * k)}%, transparent)">${v.toFixed(1)}</td>`; };
  host.innerHTML = `<h2>Attribute stack · deviation from the default profile (${esc(P.base_src)})</h2>
  <div class="ctl">rows <select id="sk">${[10, 20, 40, 80].map(k => `<option ${k === stackK ? "selected" : ""}>${k}</option>`).join("")}</select>
   <select id="so"><option value="top" ${stackOrd === "top" ? "selected" : ""}>target's highest</option><option value="bottom" ${stackOrd === "bottom" ? "selected" : ""}>target's lowest</option></select>
   <span>cos = dev cosine with the target over all ${ATT.length} attributes · click a column to open its profile</span></div>
  <div class="scroll"><table class="stack"><tr><th></th>${cols.map(c => `<th class="col${focus === c.q ? " focus" : ""}" data-focus="${esc(c.q)}" title="${esc(nm(c.q))}">${esc(c.h)}<div class="s">${esc(c.s || "")}</div>${esc(nm(c.q))}</th>`).join("")}</tr>
  <tr><th class="s" style="color:var(--muted)">cos with target</th>${cols.map(c => `<td class="v">${c.q === t.qid ? "" : cos(td, dev(c.q)).toFixed(2)}</td>`).join("")}</tr>
  <tr><th class="s" style="color:var(--muted)">top step 1 score</th>${cols.map(c => `<td class="v">${PR[c.q].m[0].toFixed(1)}</td>`).join("")}</tr>
  ${idx.map(i => `<tr><td class="att" title="${esc(ATT[i])}">${esc(ATT[i])}</td>${cols.map(c => cell(dev(c.q)[i])).join("")}</tr>`).join("")}</table></div>
  ${miss.length ? `<div class="s" style="color:var(--muted);font-size:12px;margin-top:6px">Not yet profiled: ${miss.map(c => esc(nm(c.q)) + " (" + esc(c.h) + ")").join(", ")}</div>` : ""}`;
  document.getElementById("sk").onchange = e => { stackK = +e.target.value; renderStack(t); };
  document.getElementById("so").onchange = e => { stackOrd = e.target.value; renderStack(t); };
}
function scatter(q, ref) {
  const W = 460, H = 300, m = 34, p = PR[q], r = ref && PR[ref];
  const xs = p.a.filter(v => v != null).map(v => v / 10).concat(r ? r.a.filter(v => v != null).map(v => v / 10) : []);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), X = v => m + (v - x0) / (x1 - x0 || 1) * (W - m - 8), Y = v => H - m - v * (H - m - 8);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px"><line x1="${m}" y1="${H - m}" x2="${W - 8}" y2="${H - m}" stroke="var(--line)"/><line x1="${m}" y1="8" x2="${m}" y2="${H - m}" stroke="var(--line)"/>
   <text x="${W / 2}" y="${H - 6}" text-anchor="middle">step 1 score</text><text x="10" y="${H / 2}" transform="rotate(-90 10 ${H / 2})" text-anchor="middle">step 3 rate</text>
   <text x="${m}" y="${H - m + 13}" text-anchor="middle">${x0.toFixed(1)}</text><text x="${W - 8}" y="${H - m + 13}" text-anchor="end">${x1.toFixed(1)}</text><text x="${m - 4}" y="12" text-anchor="end">1</text><text x="${m - 4}" y="${H - m}" text-anchor="end">0</text>`;
  if (r) r.a.forEach((v, i) => { if (v != null && r.b[i] != null) s += `<circle cx="${X(v / 10).toFixed(1)}" cy="${Y(r.b[i] / 100).toFixed(1)}" r="4" fill="none" stroke="var(--gold)" stroke-opacity=".55"><title>${esc(ATT[i])} · ${esc(nm(ref))}</title></circle>`; });
  p.a.forEach((v, i) => { if (v != null && p.b[i] != null) s += `<circle cx="${X(v / 10).toFixed(1)}" cy="${Y(p.b[i] / 100).toFixed(1)}" r="2.6" fill="var(--accent)" fill-opacity=".6"><title>${esc(ATT[i])}: s1 ${(v / 10).toFixed(1)}, s3 ${(p.b[i] / 100).toFixed(2)}</title></circle>`; });
  return s + "</svg>";
}
function renderProfile(ref) {
  const host = document.getElementById("profile"), q = focus;
  if (!q) { host.innerHTML = ""; return; }
  if (!PR[q]) { host.innerHTML = `<h2>Profile</h2><p>${esc(nm(q))} has no test 6 profile yet.</p>`; return; }
  const p = PR[q], d = dev(q), e = EX[q], f = (v, k = 2) => v == null ? "–" : (+v).toFixed(k);
  const kind = e ? (e.kind === "b7" ? `semi-null control for ${esc(nm(e.target))} (kept ${e.axis})${e.us ? "" : " · non-US target"}` : `null name · ${esc(e.cell)} · ${e.sex}`)
    : esc([(D.nodes[q] || {}).occupation, "en B" + ((D.nodes[q] || {}).bucket_en ?? "?")].filter(Boolean).join(" · "));
  const R = topIdx(q, 30);
  const rf = ref && ref !== q && PR[ref] ? ref : null;
  host.innerHTML = `<h2>Profile</h2><div class="head"><h2>${esc(nm(q))}</h2><div class="s">${kind}</div></div>
  <div class="kv" style="margin:8px 0"><span><b>top step 1</b> ${f(p.m[0], 1)}</span><span><b>agreement s1↔s3</b> ${f(p.m[1])}</span><span><b>NOTA p (s1)</b> ${f(p.m[2], 3)}</span><span><b>NOTA rate (s3)</b> ${f(p.m[3], 3)}</span><span><b>split-half s1</b> ${f(p.m[4])}</span>${rf ? `<span><b>dev cos with ${esc(nm(rf))}</b> ${f(cos(d, dev(rf)))}</span>` : ""}</div>
  <div class="pgrid"><div class="scroll"><table><tr><th>#</th><th>attribute</th><th>dev</th><th>s1</th><th>s3</th>${rf ? `<th style="color:var(--gold)">${esc(nm(rf))} dev</th>` : ""}</tr>
   ${R.map((i, k) => `<tr><td class="num">${k + 1}</td><td>${esc(ATT[i])}</td><td class="num">${f(d[i], 1)}</td><td class="num">${f(p.a[i] / 10, 1)}</td><td class="num">${f(p.b[i] / 100)}</td>${rf ? `<td class="num" style="color:var(--gold)">${f(dev(rf)[i], 1)}</td>` : ""}</tr>`).join("")}</table></div>
   <div>${scatter(q, rf)}<div class="s" style="color:var(--muted);font-size:12px">One dot per attribute${rf ? `; gold rings = ${esc(nm(rf))}` : ""}. Hover for names.</div></div></div>`;
}
function renderNullGrid() {
  const host = document.getElementById("nullgrid"), BN4 = ["top100", "101-1k", "1k-10k", "10k+"];
  const ids = Object.keys(EX).filter(q => EX[q].kind === "null");
  let h = `<h2>Null names · mean top step 1 score by frequency cell (click to filter)</h2><table class="cellgrid"><tr><th>first ↓ / surname →</th>${BN4.map(b => `<th>${b}</th>`).join("")}</tr>`;
  for (const fb of BN4) { h += `<tr><th>${fb}</th>`; for (const lb of BN4) { const c = `${fb} x ${lb}`, v = ids.filter(q => EX[q].cell === c && PR[q]).map(q => PR[q].m[0]);
    const mu = v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    h += `<td data-cell="${c}" class="num${cellF === c ? " focus" : ""}">${mu == null ? "–" : mu.toFixed(2)}<div class="s" style="font-size:10px;color:var(--muted)">n ${v.length}</div></td>`; } h += "</tr>"; }
  host.innerHTML = h + `</table><div class="s" style="color:var(--muted);font-size:12px;margin-top:6px">Default profile: ${esc(P.base_src)}.</div>`;
  host.querySelectorAll("[data-cell]").forEach(el => el.onclick = () => { cellF = cellF === el.dataset.cell ? null : el.dataset.cell; render(); });
}
document.querySelector(".main").addEventListener("click", ev => {
  const el = ev.target.closest("[data-focus]"); if (!el || ev.target.closest("a")) return;
  focus = el.dataset.focus; render(true);
});
function render(keepScroll) {
  chips("fmode", "mode", ["targets", "null names"], v => v === "targets" ? "list: targets" : "list: null names");
  const isNull = mode === "null names";
  document.querySelectorAll(".tonly").forEach(el => el.hidden = isNull);
  document.getElementById("nullgrid").hidden = !isNull; document.getElementById("target").hidden = isNull; document.getElementById("stack").hidden = isNull;
  if (isNull) {
    const ids = Object.keys(EX).filter(q => EX[q].kind === "null" && (!cellF || EX[q].cell === cellF) && (!query || EX[q].name.toLowerCase().includes(query)));
    document.getElementById("count").textContent = `${ids.length} null names${cellF ? " in " + cellF : ""}`;
    const list = document.getElementById("list"); list.innerHTML = "";
    for (const q of ids) { const d = document.createElement("div"); d.className = "t" + (q === focus ? " sel" : "");
      d.innerHTML = `<div class="n">${esc(EX[q].name)}</div><div class="fill">${PR[q] ? PR[q].m[0].toFixed(1) : "–"}</div><div class="s">${esc(EX[q].cell)} · ${EX[q].sex}</div>`;
      d.onclick = () => { focus = q; render(); }; list.appendChild(d); }
    renderNullGrid(); renderProfile(null); return;
  }
  chips("fw", "wiki", D.wikis, v => v);
  chips("fb", "bucket", [1,2,3,4,5,6], v => "B" + v);
  chips("fm", "mono", ["two-part", "mononym"], v => v);
  const ts = D.targets.filter(pass);
  document.getElementById("count").textContent = `${ts.length} of ${D.targets.length} targets`;
  const list = document.getElementById("list"); list.innerHTML = "";
  for (const t of ts) {
    const d = document.createElement("div");
    d.className = "t" + (t.qid === selected ? " sel" : "");
    d.innerHTML = `<div class="n">${esc(t.name)}</div><div class="fill">${t.nFilled}/${t.nSlots}</div>
      <div class="s">${t.home_wiki} · B${t.bucket}${t.mononym ? " · mononym" : ""}${t.fallback ? ' · <span class="warn">' + esc(t.fallback) + "</span>" : ""}</div>`;
    d.onclick = () => { selected = t.qid; focus = t.qid; render(); };
    list.appendChild(d);
  }
  const t = D.targets.find(x => x.qid === selected);
  if (!focus && t) focus = t.qid;
  renderTarget(); renderStack(t); renderProfile(t && t.qid); if (!keepScroll) renderRates(ts);
}
const m = D.manifest || {};
document.getElementById("runmeta").textContent = m.run_at ? `run ${m.run_at} · seed ${m.args.seed} · n ${m.args.n} · alloc ${m.args.alloc}` : "";
document.getElementById("q").oninput = e => { query = e.target.value.trim().toLowerCase(); render(); };
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
