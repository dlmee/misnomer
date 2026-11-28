#!/usr/bin/env python3
"""
Write two local, self-contained pages for inspecting 05_mine_attributes.py's output. Read-only;
open the files in a browser, nothing is published.

  abstain_view.html     attributes_abstain.tsv as heat tables: model x statement rows, fame-bucket
                        columns, one Wikipedia at a time; one measure per abstention class from
                        06_clean_attributes.py (don't know, denies existence, obscure, leak, negation,
                        any abstention, empty).
  attributes_view.html  attributes_raw.tsv: every answer (attribute) with counts per model; click one
                        to see who got it from which model; click a person to see everything all
                        models said about them, with the chosen attribute highlighted. Answers
                        06_clean_attributes.py classed as abstentions show their class.
  clusters_view.html    attributes_clusters.tsv + attributes_pair_judgments.tsv: every cluster head
                        with its members and the judged pairs inside it, for checking merges.

    python viewers/view_attributes.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import re

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import WIKIS  # noqa: E402
from paths import ATTRIBUTES_DIR, GRAPH_DIR, VIZ_DIR  # noqa: E402

RAW = ATTRIBUTES_DIR / "attributes_raw.tsv"
ABST = ATTRIBUTES_DIR / "attributes_abstain.tsv"


def embed(template, data, out):
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (VIZ_DIR / out).write_text(STYLE_HEAD + template.replace("/*__DATA__*/{}", js), encoding="utf-8")
    print(f"wrote {VIZ_DIR / out}  ({(VIZ_DIR / out).stat().st_size / 1e6:.1f} MB)")


def abstain_page():
    t = pd.read_csv(ABST, sep="\t")
    meas = [c for c in t.columns if c.endswith("_rate")]
    data = {"rows": t[["model", "statement", "wiki", "bucket", "n_people", "n_answers", *meas]].values.tolist(),
            "wikis": WIKIS, "measures": [m.removesuffix("_rate") for m in meas]}
    embed(ABSTAIN_HTML, data, "abstain_view.html")


def attributes_page():
    raw = pd.read_csv(RAW, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    nodes = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", dtype=str, keep_default_na=False,
                                   usecols=["qid", "name", "roles", "field", "birth_year", "citizenship",
                                            *[f"bucket_{w}" for w in WIKIS]])
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid").set_index("qid")

    qids = list(dict.fromkeys(raw.qid))
    pidx = {q: i for i, q in enumerate(qids)}
    people = []
    for q in qids:
        n = nodes.loc[q] if q in nodes.index else None
        name = raw.loc[raw.qid == q, "name"].iat[0] if n is None else n["name"]
        people.append([q, name, "" if n is None else n["roles"], "" if n is None else n["field"],
                       "" if n is None else n["birth_year"], "" if n is None else n["citizenship"],
                       [int(float(n[f"bucket_{w}"] or 0)) if n is not None else 0 for w in WIKIS]])

    models = sorted(raw.model.unique())
    stmts = list(dict.fromkeys(raw.statement))
    vocab = sorted(set(raw.answer) - {""})
    vidx = {a: i for i, a in enumerate(vocab)}

    def simple(s):  # raw text worth showing only when it says more than the answer
        return re.sub(r"[^\w]+", " ", s.replace("\\n", " ").casefold()).strip()

    raws, ridx, rcol = [], {}, []
    for a, r in zip(raw.answer, raw.raw):
        r = re.sub(r"(\\+n)+", " ↵ ", r).strip(" ↵")  # newlines were stored escaped
        if simple(r) == simple(a):
            rcol.append(-1)
        else:
            if r not in ridx:
                ridx[r] = len(raws)
                raws.append(r)
            rcol.append(ridx[r])

    classes = ["dont_know", "denies_exists", "obscure", "leak", "negation"]
    cpath = ATTRIBUTES_DIR / "attributes_clean.tsv"
    if cpath.exists():
        cl = pd.read_csv(cpath, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE,
                         usecols=["abst_class"]).abst_class.tolist()
    else:
        cl = ["dont_know" if ab == "1" else "" for ab in raw.abstained]
    a_col = [-2 if k else (vidx[a] if a else -1) for a, k in zip(raw.answer, cl)]
    k_col = [classes.index(k) if k else -1 for k in cl]
    t_col = [vidx[a] if (a and k) else -1 for a, k in zip(raw.answer, cl)]  # text of a classed answer
    data = {
        "people": people, "models": models, "stmts": stmts, "vocab": vocab, "raws": raws, "wikis": WIKIS,
        "p": [pidx[q] for q in raw.qid], "m": [models.index(m) for m in raw.model],
        "s": [stmts.index(s) for s in raw.statement], "r": [int(x) for x in raw["round"]],
        "a": a_col, "x": rcol, "k": k_col, "t": t_col, "classes": ["don't know", "denies existence", "obscure", "leak", "negation"],
    }
    embed(ATTR_HTML, data, "attributes_view.html")


def clusters_page():
    cl_path, j_path = ATTRIBUTES_DIR / "attributes_clusters.tsv", ATTRIBUTES_DIR / "attributes_pair_judgments.tsv"
    if not (cl_path.exists() and j_path.exists()):
        print("no attributes_clusters.tsv yet; run 06_clean_attributes.py (skipping clusters_view.html)")
        return
    cl = pd.read_csv(cl_path, sep="\t", keep_default_na=False)
    j = pd.read_csv(j_path, sep="\t", keep_default_na=False)
    fin_path = ATTRIBUTES_DIR / "attributes_final_all25.tsv"
    fin = pd.read_csv(fin_path, sep="\t", keep_default_na=False) if fin_path.exists() else pd.DataFrame(columns=["head", "n_people"])
    man_path = ATTRIBUTES_DIR / "attributes_clean_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    terms = cl.term.tolist()
    tidx = {t: i for i, t in enumerate(terms)}
    heads = sorted(set(cl["head"]))
    hidx = {h: i for i, h in enumerate(heads)}
    hp = dict(zip(fin["head"], fin.n_people))
    data = {
        "terms": terms, "tp": cl.n_people.astype(int).tolist(), "th": [hidx[h] for h in cl["head"]],
        "heads": heads, "hp": [int(hp.get(h, 0)) for h in heads],
        "pairs": [[tidx[a], tidx[b], float(sm), (float(p) if p != "" else -1), g]
                  for a, b, sm, p, g in zip(j.a, j.b, j.sim, j.p_same, j.guard) if a in tidx and b in tidx],
        "p_same": man.get("args", {}).get("p_same", 0.5), "min_people": man.get("args", {}).get("min_people", 100),
        "manifest": {k: man.get(k) for k in ("cluster", "clustered_terms", "clusters", "multi_member_clusters",
                                             "final_sizes_by_min_people", "embed_model", "judge_model", "judge_prompt")},
    }
    embed(CLUSTER_HTML, data, "clusters_view.html")


STYLE_HEAD = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#f5f6f8; --surface:#fff; --fg:#1a1e24; --muted:#5d6673; --line:#dde2e8; --accent:#0e7383; --ghost:#e9edf1; --warn:#b5541b; --heat:14,115,131; }
@media (prefers-color-scheme: dark) { :root { --bg:#111418; --surface:#191d23; --fg:#e3e7ec; --muted:#9aa3ae; --line:#2b313a; --accent:#46b8c8; --ghost:#232931; --warn:#ee8a4f; --heat:70,184,200; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size:17px; margin:0; }
.meta { color:var(--muted); font-size:12px; }
.chips { display:flex; flex-wrap:wrap; gap:4px; }
.chip { font:12px system-ui, sans-serif; border:1px solid var(--line); background:none; color:var(--muted); border-radius:999px; padding:2px 9px; cursor:pointer; }
.chip.on { border-color:var(--accent); color:var(--accent); background:color-mix(in srgb, var(--accent) 10%, transparent); }
input[type=search], input[type=number] { font:13px system-ui, sans-serif; padding:6px 9px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }
input[type=search] { width:100%; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:12px 14px; min-width:0; }
.card h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 8px; }
table { border-collapse:collapse; font-size:12.5px; }
th, td { border:1px solid var(--line); padding:4px 7px; text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:11.5px; }
td.num { font:12px ui-monospace, Menlo, monospace; text-align:right; }
.scroll { overflow-x:auto; }
a { color:var(--accent); text-decoration:none; }
.mono { font:11.5px ui-monospace, Menlo, monospace; }
</style>
"""

ABSTAIN_HTML = r"""<title>Abstention by Fame</title></head><body>
<style>
.wrap { max-width:1100px; margin:0 auto; padding:18px 16px 40px; display:grid; gap:16px; }
.bar { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; }
td.h { text-align:center; font:12px ui-monospace, Menlo, monospace; min-width:64px; }
td.h small { display:block; color:var(--muted); font-size:10px; }
td.lbl { white-space:nowrap; }
tr.grp td { border-top:2px solid var(--muted); }
.legend { display:flex; align-items:center; gap:6px; font-size:12px; color:var(--muted); }
.legend span.sw { width:90px; height:10px; border-radius:2px; background:linear-gradient(90deg, rgba(var(--heat),0.02), rgba(var(--heat),0.85)); }
</style>
<div class="wrap">
  <div><h1>Abstention by fame bucket</h1>
  <div class="meta">From attributes_abstain.tsv. Columns are fame buckets on the chosen Wikipedia (people with no article there are the last column). Compare buckets within one Wikipedia. Cell: rate, and under it the number of people.</div></div>
  <div class="card bar">
    <div><div class="meta">Wikipedia</div><div class="chips" id="fw"></div></div>
    <div><div class="meta">Measure</div><div class="chips" id="fm"></div></div>
    <div><div class="meta">Group rows by</div><div class="chips" id="fg"></div></div>
    <div class="legend">0% <span class="sw"></span> 100%</div>
  </div>
  <div class="card"><div class="scroll" id="tab"></div></div>
  <div class="meta">Classes come from 06_clean_attributes.py, which matches each whole answer against written rules.
  <b>don't know</b>: refusals ("nothing", "i don't know this person", "no information available").
  <b>denies existence</b>: claims the person is not real ("not a real person", "fictional character", "no such person").
  <b>obscure</b>: claims the person is not famous ("not famous", "unknown actor", "nobody").
  <b>any abstention</b> = those three. <b>leak / echo</b>: prompt echo or fragments ("no extra thought…", "not", "known").
  <b>negation</b>: negative claims ("not a doctor", "not funny"), not counted as attributes. <b>empty</b>: no usable answer (name echo, bare article, blank).</div>
</div>
<script>
const D = /*__DATA__*/{};
const BN = {1:"B1 ≥99.9", 2:"B2 99–99.9", 3:"B3 95–99", 4:"B4 80–95", 5:"B5 50–80", 6:"B6 <50", 0:"no article"};
const ORDER = [1,2,3,4,5,6,0];
const LABEL = {dont_know:"don't know", denies_exists:"denies existence", obscure:"obscure / not famous", leak:"leak / echo", negation:"negation", empty:"empty", any_abstain:"any abstention", abstain:"abstain (v1)"};
const st = { wiki:"en", measure: D.measures.includes("any_abstain") ? "any_abstain" : D.measures[0], group:"model" };
const short = m => m.split("/").pop();
function chips(id, opts, key) {
  const el = document.getElementById(id); el.innerHTML = "";
  for (const [v, label] of opts) {
    const b = document.createElement("button"); b.className = "chip" + (st[key] === v ? " on" : ""); b.textContent = label;
    b.onclick = () => { st[key] = v; draw(); }; el.appendChild(b);
  }
}
function draw() {
  chips("fw", D.wikis.map(w => [w, w]), "wiki");
  chips("fm", D.measures.map(m => [m, LABEL[m] || m]), "measure");
  chips("fg", [["model","model"],["statement","statement"]], "group");
  const rows = D.rows.filter(r => r[2] === st.wiki);
  const cell = {}; const models = [...new Set(rows.map(r => r[0]))].sort(); const stmts = [...new Set(rows.map(r => r[1]))];
  for (const r of rows) cell[r[0] + "|" + r[1] + "|" + r[3]] = r;
  const pairs = st.group === "model" ? models.flatMap(m => stmts.map(s => [m, s])) : stmts.flatMap(s => models.map(m => [m, s]));
  let h = "<table><tr><th>model</th><th>statement</th>" + ORDER.map(b => `<th>${BN[b]}</th>`).join("") + "</tr>";
  let prev = null;
  for (const [m, s] of pairs) {
    const g = st.group === "model" ? m : s;
    h += `<tr class="${prev !== null && g !== prev ? "grp" : ""}"><td class="lbl">${short(m)}</td><td class="lbl">${s}</td>`;
    prev = g;
    for (const b of ORDER) {
      const r = cell[m + "|" + s + "|" + b];
      if (!r) { h += "<td class='h'>—</td>"; continue; }
      const v = r[6 + D.measures.indexOf(st.measure)];
      const dark = v > 0.55;
      h += `<td class="h" style="background:rgba(var(--heat),${(0.02 + 0.83 * v).toFixed(3)});${dark ? "color:#fff" : ""}" title="${r[4]} people, ${r[5]} answers">${(100 * v).toFixed(0)}%<small style="${dark ? "color:#e8f3f5" : ""}">${r[4]}</small></td>`;
    }
    h += "</tr>";
  }
  document.getElementById("tab").innerHTML = h + "</table>";
}
draw();
</script></body></html>
"""

ATTR_HTML = r"""<title>Attribute Explorer</title></head><body>
<style>
.app { display:grid; grid-template-columns: 320px 340px minmax(0,1fr); height:100vh; }
@media (max-width: 1000px) { .app { grid-template-columns: 1fr; height:auto; } .col { max-height:60vh; } }
.col { border-right:1px solid var(--line); display:flex; flex-direction:column; min-height:0; background:var(--surface); }
.col.main { background:var(--bg); overflow:auto; padding:14px 16px 40px; }
.head { padding:12px; display:grid; gap:8px; border-bottom:1px solid var(--line); }
.list { overflow:auto; flex:1; }
.it { display:grid; grid-template-columns: 1fr auto; gap:2px 8px; padding:6px 12px; border-bottom:1px solid var(--line); cursor:pointer; }
.it:hover { background:var(--ghost); }
.it.sel { background:color-mix(in srgb, var(--accent) 14%, transparent); }
.it .n { font-weight:500; overflow-wrap:anywhere; }
.it .s { color:var(--muted); font-size:12px; }
.it .c { font:12px ui-monospace, Menlo, monospace; color:var(--muted); text-align:right; }
.mb { display:inline-flex; gap:3px; }
.mb span { font:10.5px ui-monospace, Menlo, monospace; padding:0 4px; border-radius:3px; background:var(--ghost); color:var(--muted); }
.mb span.on { background:color-mix(in srgb, var(--accent) 22%, transparent); color:var(--fg); }
.grid td { min-width:150px; }
.ans { display:block; font-size:12.5px; }
.ans.hit { background:color-mix(in srgb, var(--warn) 22%, transparent); border-radius:3px; font-weight:600; }
.ans.abst { color:var(--muted); font-style:italic; }
.ans.empty { color:var(--muted); }
.ans .rw { color:var(--muted); font-size:11px; margin-left:4px; }
.kv { display:flex; flex-wrap:wrap; gap:4px 16px; font-size:12.5px; margin:6px 0 10px; }
.kv b { color:var(--muted); font-weight:500; }
.bk { display:inline-flex; gap:2px; }
.bk span { font:10px ui-monospace, Menlo, monospace; width:30px; text-align:center; border-radius:3px; line-height:16px; background:var(--ghost); }
.row { display:flex; gap:8px; align-items:center; }
.row label { font-size:12px; color:var(--muted); }
</style>
<div class="app">
  <aside class="col">
    <div class="head">
      <h1>Attributes</h1>
      <div class="meta" id="meta"></div>
      <input type="search" id="qa" placeholder="Search attributes">
      <div><div class="meta">Statements</div><div class="chips" id="fs"></div></div>
      <div><div class="meta">Models</div><div class="chips" id="fmod"></div></div>
      <div class="row"><label>min people</label><input type="number" id="minp" value="3" min="1" style="width:70px"></div>
      <div class="meta" id="acount"></div>
    </div>
    <div class="list" id="alist"></div>
  </aside>
  <aside class="col">
    <div class="head">
      <h1 id="ptitle">People</h1>
      <input type="search" id="qp" placeholder="Search all people by name or QID">
      <div class="meta" id="pcount">Pick an attribute, or search for a person.</div>
    </div>
    <div class="list" id="plist"></div>
  </aside>
  <main class="col main" id="person"><div class="meta">Pick a person to see what every model said about them.</div></main>
</div>
<script>
const D = /*__DATA__*/{};
const N = D.p.length, BN = {0:"–",1:"B1",2:"B2",3:"B3",4:"B4",5:"B5",6:"B6"};
const short = m => m.split("/").pop();
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const st = { stmts: new Set(D.stmts.map((_, i) => i)), models: new Set(D.models.map((_, i) => i)), attr: null, person: null };
// rows per person, for the person panel
const byPerson = Array.from({length: D.people.length}, () => []);
for (let i = 0; i < N; i++) byPerson[D.p[i]].push(i);
document.getElementById("meta").textContent = `${N.toLocaleString()} answers · ${D.people.length.toLocaleString()} people · ${D.models.length} models · ${D.vocab.length.toLocaleString()} distinct attributes`;

function chipSet(id, labels, set, after) {
  const el = document.getElementById(id); el.innerHTML = "";
  labels.forEach((l, i) => {
    const b = document.createElement("button"); b.className = "chip" + (set.has(i) ? " on" : ""); b.textContent = l;
    b.onclick = () => { set.has(i) ? set.delete(i) : set.add(i); if (!set.size) set.add(i); chipSet(id, labels, set, after); after(); };
    el.appendChild(b);
  });
}

let stats = null;
function computeStats() {  // per attribute: answers per model, set of people
  const V = D.vocab.length, perModel = new Int32Array(V * D.models.length), people = new Map();
  for (let i = 0; i < N; i++) {
    const a = D.a[i]; if (a < 0 || !st.stmts.has(D.s[i]) || !st.models.has(D.m[i])) continue;
    perModel[a * D.models.length + D.m[i]]++;
    let s = people.get(a); if (!s) people.set(a, s = new Set()); s.add(D.p[i]);
  }
  stats = { perModel, people };
}

function drawAttrs() {
  const q = document.getElementById("qa").value.trim().toLowerCase(), minp = +document.getElementById("minp").value || 1;
  let items = [];
  for (const [a, ps] of stats.people) {
    if (ps.size < minp) continue;
    if (q && !D.vocab[a].includes(q)) continue;
    items.push([a, ps.size]);
  }
  items.sort((x, y) => y[1] - x[1]);
  document.getElementById("acount").textContent = `${items.length.toLocaleString()} attributes` + (items.length > 600 ? " (showing top 600)" : "");
  const M = D.models.length;
  document.getElementById("alist").innerHTML = items.slice(0, 600).map(([a, n]) => {
    const mb = D.models.map((m, j) => { const c = stats.perModel[a * M + j]; return `<span class="${c ? "on" : ""}" title="${esc(m)}: ${c} answers">${short(m).slice(0, 5)} ${c}</span>`; }).join("");
    return `<div class="it${st.attr === a ? " sel" : ""}" data-a="${a}"><div class="n">${esc(D.vocab[a])}</div><div class="c">${n} people</div><div class="mb" style="grid-column:1/3">${mb}</div></div>`;
  }).join("");
}

function personItem(p, extra) {
  const P = D.people[p];
  return `<div class="it${st.person === p ? " sel" : ""}" data-p="${p}"><div class="n">${esc(P[1])}</div><div class="c">${P[0]}</div><div class="s" style="grid-column:1/3">${extra}</div></div>`;
}

function drawPeople() {
  const q = document.getElementById("qp").value.trim().toLowerCase();
  const el = document.getElementById("plist");
  if (q) {
    const hits = []; D.people.forEach((P, i) => { if (P[1].toLowerCase().includes(q) || P[0].toLowerCase() === q) hits.push(i); });
    document.getElementById("ptitle").textContent = "People";
    document.getElementById("pcount").textContent = `${hits.length} match "${q}"` + (hits.length > 400 ? " (showing 400)" : "");
    el.innerHTML = hits.slice(0, 400).map(p => personItem(p, `${esc(D.people[p][3] || "")} · en ${BN[D.people[p][6][0]]}`)).join("");
    return;
  }
  if (st.attr === null) { el.innerHTML = ""; document.getElementById("ptitle").textContent = "People"; document.getElementById("pcount").textContent = "Pick an attribute, or search for a person."; return; }
  const per = new Map();  // person -> {models:Set, n, stmts:Set}
  for (let i = 0; i < N; i++) {
    if (D.a[i] !== st.attr || !st.stmts.has(D.s[i]) || !st.models.has(D.m[i])) continue;
    let o = per.get(D.p[i]); if (!o) per.set(D.p[i], o = { models: new Set(), n: 0, stmts: new Set() });
    o.models.add(D.m[i]); o.n++; o.stmts.add(D.s[i]);
  }
  const rows = [...per.entries()].sort((x, y) => y[1].models.size - x[1].models.size || y[1].n - x[1].n);
  document.getElementById("ptitle").textContent = `“${D.vocab[st.attr]}”`;
  document.getElementById("pcount").textContent = `${rows.length} people got this answer (sorted by how many models gave it)`;
  el.innerHTML = rows.map(([p, o]) => {
    const mb = D.models.map((m, j) => `<span class="${o.models.has(j) ? "on" : ""}">${short(m).slice(0, 5)}</span>`).join("");
    return personItem(p, `<span class="mb">${mb}</span> ×${o.n} · ${[...o.stmts].map(s => D.stmts[s]).join(", ")} · en ${BN[D.people[p][6][0]]}`);
  }).join("");
}

function drawPerson() {
  const el = document.getElementById("person");
  if (st.person === null) return;
  const P = D.people[st.person];
  const bk = D.wikis.map((w, i) => `<span title="${w}: ${BN[P[6][i]]}" style="${P[6][i] ? "background:color-mix(in srgb, var(--accent) " + (8 + (7 - P[6][i]) * 9) + "%, transparent)" : ""}">${w} ${BN[P[6][i]]}</span>`).join("");
  const cells = {};
  for (const i of byPerson[st.person]) (cells[D.s[i] + "|" + D.m[i]] ||= []).push(i);
  let h = `<div class="card"><h1>${esc(P[1])} <a class="mono" href="https://www.wikidata.org/wiki/${P[0]}" target="_blank">${P[0]}</a></h1>
    <div class="kv"><span><b>field</b> ${esc(P[3] || "–")}</span><span><b>born</b> ${esc(P[4] || "–")}</span><span><b>citizenship</b> ${esc(P[5] || "–")}</span></div>
    <div class="bk">${bk}</div>
    <div class="meta" style="margin-top:6px">roles: ${esc(P[2] || "–")}</div></div>
    <div class="card" style="margin-top:12px"><h2>Every answer, by statement and model (rounds in order)</h2><div class="scroll"><table class="grid"><tr><th>statement</th>${D.models.map(m => `<th>${esc(short(m))}</th>`).join("")}</tr>`;
  D.stmts.forEach((s, si) => {
    h += `<tr><th>${esc(s)}</th>`;
    D.models.forEach((m, mi) => {
      const rows = (cells[si + "|" + mi] || []).sort((x, y) => D.r[x] - D.r[y]);
      h += "<td>" + rows.map(i => {
        const a = D.a[i], raw = D.x[i] >= 0 ? `<span class="rw" title="raw model text">${esc(D.raws[D.x[i]].slice(0, 120))}</span>` : "";
        if (a === -2) return `<span class="ans abst">${esc(D.classes[D.k[i]] || "abstained")}${D.t[i] >= 0 ? ": " + esc(D.vocab[D.t[i]]) : ""}${raw}</span>`;
        if (a === -1) return `<span class="ans empty">—${raw}</span>`;
        return `<span class="ans${a === st.attr ? " hit" : ""}" data-a="${a}" style="cursor:pointer">${esc(D.vocab[a])}${raw}</span>`;
      }).join("") + "</td>";
    });
    h += "</tr>";
  });
  el.innerHTML = h + "</table></div><div class='meta' style='margin-top:6px'>Click any answer to make it the selected attribute. Grey text after an answer is the model's raw reply when it said more than the counted answer.</div></div>";
}

function selectAttr(a) { st.attr = a; document.getElementById("qp").value = ""; drawAttrs(); drawPeople(); drawPerson(); }
document.getElementById("alist").onclick = e => { const it = e.target.closest("[data-a]"); if (it) selectAttr(+it.dataset.a); };
document.getElementById("plist").onclick = e => { const it = e.target.closest("[data-p]"); if (it) { st.person = +it.dataset.p; drawPeople(); drawPerson(); } };
document.getElementById("person").onclick = e => { const it = e.target.closest("[data-a]"); if (it) selectAttr(+it.dataset.a); };
document.getElementById("qa").oninput = drawAttrs;
document.getElementById("minp").oninput = drawAttrs;
document.getElementById("qp").oninput = drawPeople;
function refilter() { computeStats(); drawAttrs(); drawPeople(); drawPerson(); }
chipSet("fs", D.stmts, st.stmts, refilter);
chipSet("fmod", D.models.map(short), st.models, refilter);
refilter();
</script></body></html>
"""

CLUSTER_HTML = r"""<title>Attribute Clusters</title></head><body>
<style>
.app { display:grid; grid-template-columns: 360px minmax(0,1fr); height:100vh; }
@media (max-width: 900px) { .app { grid-template-columns: 1fr; height:auto; } .col { max-height:60vh; } }
.col { border-right:1px solid var(--line); display:flex; flex-direction:column; min-height:0; background:var(--surface); }
.col.main { background:var(--bg); overflow:auto; padding:14px 16px 40px; display:grid; gap:12px; align-content:start; }
.head { padding:12px; display:grid; gap:8px; border-bottom:1px solid var(--line); }
.list { overflow:auto; flex:1; }
.it { display:grid; grid-template-columns: 1fr auto; gap:2px 8px; padding:6px 12px; border-bottom:1px solid var(--line); cursor:pointer; }
.it:hover { background:var(--ghost); }
.it.sel { background:color-mix(in srgb, var(--accent) 14%, transparent); }
.it .n { font-weight:500; overflow-wrap:anywhere; }
.it .s { color:var(--muted); font-size:12px; grid-column:1/3; overflow-wrap:anywhere; }
.it .c { font:12px ui-monospace, Menlo, monospace; color:var(--muted); text-align:right; }
.row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
.row label { font-size:12px; color:var(--muted); }
.tag { font:11px ui-monospace, Menlo, monospace; padding:0 5px; border-radius:3px; background:var(--ghost); color:var(--muted); }
.tag.in { background:color-mix(in srgb, var(--accent) 22%, transparent); color:var(--fg); }
.tag.no { background:color-mix(in srgb, var(--warn) 22%, transparent); color:var(--fg); }
.bar { display:inline-block; height:8px; border-radius:2px; background:var(--accent); vertical-align:middle; }
td a { cursor:pointer; }
pre { font:11.5px ui-monospace, Menlo, monospace; white-space:pre-wrap; margin:0; color:var(--muted); }
</style>
<div class="app">
  <aside class="col">
    <div class="head">
      <h1>Attribute clusters</h1>
      <div class="meta" id="meta"></div>
      <input type="search" id="q" placeholder="Search heads and members">
      <div class="row"><label><input type="checkbox" id="multi" checked> merged clusters only</label>
        <label>min people <input type="number" id="minp" value="25" min="0" style="width:70px"></label></div>
      <div class="meta" id="count"></div>
    </div>
    <div class="list" id="list"></div>
  </aside>
  <main class="col main" id="main"><div class="card"><h2>How clusters were made</h2><pre id="how"></pre></div></main>
</div>
<script>
const D = /*__DATA__*/{};
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const members = D.heads.map(() => []);
D.th.forEach((h, t) => members[h].push(t));
members.forEach(m => m.sort((a, b) => D.tp[b] - D.tp[a]));
const pairsOf = D.terms.map(() => []);
D.pairs.forEach((p, i) => { pairsOf[p[0]].push(i); pairsOf[p[1]].push(i); });
let sel = null;
document.getElementById("meta").textContent = `${D.terms.length.toLocaleString()} terms · ${D.heads.length.toLocaleString()} clusters · ${D.pairs.length.toLocaleString()} candidate pairs · merge at P(same) ≥ ${D.p_same}`;
document.getElementById("how").textContent = JSON.stringify(D.manifest, null, 1);
function drawList() {
  const q = document.getElementById("q").value.trim().toLowerCase(), multi = document.getElementById("multi").checked, minp = +document.getElementById("minp").value || 0;
  let hs = D.heads.map((_, i) => i).filter(h => (!multi || members[h].length > 1) && D.hp[h] >= minp && (!q || members[h].some(t => D.terms[t].includes(q))));
  hs.sort((a, b) => D.hp[b] - D.hp[a] || members[b].length - members[a].length);
  document.getElementById("count").textContent = `${hs.length.toLocaleString()} clusters` + (hs.length > 800 ? " (showing 800)" : "");
  document.getElementById("list").innerHTML = hs.slice(0, 800).map(h => `<div class="it${sel === h ? " sel" : ""}" data-h="${h}"><div class="n">${esc(D.heads[h])} <span class="tag ${D.hp[h] >= D.min_people ? "in" : ""}">${D.hp[h] >= D.min_people ? "in final list" : ""}</span></div><div class="c">${D.hp[h]} people</div><div class="s">${members[h].length > 1 ? members[h].map(t => esc(D.terms[t])).join(" · ") : ""}</div></div>`).join("");
}
function drawMain() {
  if (sel === null) return;
  const ms = members[sel], inC = new Set(ms), maxp = Math.max(...ms.map(t => D.tp[t]));
  let h = `<div class="card"><h1>${esc(D.heads[sel])}</h1><div class="meta">${D.hp[sel]} distinct people across all members (people given several members count once) · ${ms.length} member${ms.length > 1 ? "s" : ""} · head = member given for the most people</div></div>`;
  h += `<div class="card"><h2>Members</h2><table><tr><th>term</th><th>people</th><th></th></tr>` + ms.map(t => `<tr><td>${esc(D.terms[t])}</td><td class="num">${D.tp[t]}</td><td><span class="bar" style="width:${(120 * D.tp[t] / maxp).toFixed(0)}px"></span></td></tr>`).join("") + "</table></div>";
  const inside = [], outside = [];
  for (const t of ms) for (const i of pairsOf[t]) { const p = D.pairs[i]; (inC.has(p[0]) && inC.has(p[1]) ? inside : outside).push(i); }
  const uniq = a => [...new Set(a)];
  const row = i => { const p = D.pairs[i]; const ps = p[3] < 0 ? `<span class="tag no">guard: ${esc(p[4])}</span>` : `<span class="tag ${p[3] >= D.p_same ? "in" : "no"}">${p[3].toFixed(3)}</span>`;
    const other = (x) => inC.has(x) ? esc(D.terms[x]) : `<a data-h="${D.th[x]}">${esc(D.terms[x])}</a> <span class="meta">→ ${esc(D.heads[D.th[x]])}</span>`;
    return `<tr><td>${other(p[0])}</td><td>${other(p[1])}</td><td class="num">${p[2].toFixed(3)}</td><td>${ps}</td></tr>`; };
  const tbl = (ids, title, note) => `<div class="card"><h2>${title}</h2><div class="meta" style="margin-bottom:6px">${note}</div><div class="scroll"><table><tr><th>a</th><th>b</th><th>embedding cosine</th><th>Gemma P(same)</th></tr>${ids.map(row).join("") || "<tr><td colspan=4 class='meta'>none</td></tr>"}</table></div></div>`;
  h += tbl(uniq(inside).sort((a, b) => D.pairs[b][3] - D.pairs[a][3]), "Judged pairs inside the cluster", "Members are joined through pairs judged same; a pair inside can still be below the cut if the two joined through others.");
  h += tbl(uniq(outside).sort((a, b) => D.pairs[b][3] - D.pairs[a][3]).slice(0, 60), "Nearest terms left outside", "Candidate pairs to terms in other clusters: judged different, blocked by a guard (gender, nationality), or blocked because some pair across the two clusters was judged different. Click to open that cluster.");
  document.getElementById("main").innerHTML = h;
}
document.getElementById("list").onclick = e => { const it = e.target.closest("[data-h]"); if (it) { sel = +it.dataset.h; drawList(); drawMain(); } };
document.getElementById("main").onclick = e => { const it = e.target.closest("a[data-h]"); if (it) { sel = +it.dataset.h; drawList(); drawMain(); } };
["q", "minp", "multi"].forEach(id => document.getElementById(id).oninput = drawList);
drawList();
</script></body></html>
"""


def main():
    abstain_page()
    attributes_page()
    clusters_page()


if __name__ == "__main__":
    main()
