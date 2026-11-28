#!/usr/bin/env python3
"""
Write generated_data/open_fields_smoke/open_fields_view.html: how far apart people are, field by field, in the open
infobox smoke test (generated_data/open_fields_smoke/smoke_open_fields.py).

For each person and field, each of the 10 answers is put back into its stem with a pronoun, embedded,
and the 10 embeddings averaged. The pronoun comes from the person's own gender answers: 7 or more of
10 saying male gives "he", 7 or more female gives "she", anything else "they" (verbs agree).

The page picks one person as the reference. Each field is a 1-D strip; every other person sits at the
cosine distance (1 - cosine) between their mean embedding and the reference's. Hover a point for the
person, the distance and their 10 answers. A column on the right lists the reference's own answers.

Categories: from each person's "kind" in the run JSON (famous = target, null, semi_null_first, semi_null_last).

    python viewers/view_open_fields.py
    python viewers/view_open_fields.py --in generated_data/live/other_run.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from paths import OPEN_FIELDS_SMOKE_DIR, ROOT  # noqa: E402

EMBED_URL = "http://172.17.96.1:1234/v1/embeddings"
EMBED_MODEL = "text-embedding-bge-base-en-v1.5"
FIELDS_TSV = ROOT / "source_data" / "infobox" / "infobox_open_fields.tsv"
OBJ = {"he": "his", "she": "her", "they": "their"}
ACC = {"he": "him", "she": "her", "they": "them"}
PLURAL = {"is": "are", "was": "were", "has": "have"}


def read(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def pronoun(answers):
    c = Counter(a.strip(" .").casefold() for a in answers)
    male = sum(v for k, v in c.items() if k in {"male", "man", "a man"})
    female = sum(v for k, v in c.items() if k in {"female", "woman", "a woman"})
    return "he" if male >= 7 else "she" if female >= 7 else "they"


def sentence(stem, pr, answer):
    """'{x}'s personality is _.' -> 'His personality is calm.'; '{x} works as _.' -> 'They work as a nurse.'"""
    s = stem.replace("{x}'s", OBJ[pr])
    s = re.sub(r"(?<=[a-z] )\{x\}", ACC[pr], s)  # object after a verb: "describes {x}" -> "describes him"
    if pr == "they":
        s = re.sub(r"\{x\} (\w+)", lambda m: "{x} " + PLURAL.get(m[1], m[1][:-1] if m[1].endswith("s") else m[1]), s)
    s = s.replace("{x}", pr)
    s = s.replace("_", answer.strip().rstrip("."))
    return s[0].upper() + s[1:]


KIND = {"famous": "target", "null": "null", "semi_null_first": "semi-null-first", "semi_null_last": "semi-null-last"}


def categories(run):
    """Category from the run's own 'kind' per person."""
    return lambda n: KIND.get(run["people"][n]["kind"], "other")


def embed(texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        body = json.dumps({"model": EMBED_MODEL, "input": texts[i:i + batch]}).encode()
        req = urllib.request.Request(EMBED_URL, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out += [d["embedding"] for d in sorted(json.load(r)["data"], key=lambda d: d["index"])]
        print(f"\r  embedded {len(out)}/{len(texts)}", end="", flush=True)
    print()
    return np.array(out, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, default=OPEN_FIELDS_SMOKE_DIR / "smoke_open_fields_gemma_t1.json")
    ap.add_argument("--out", type=Path, default=OPEN_FIELDS_SMOKE_DIR / "open_fields_view.html")
    a = ap.parse_args()

    run = json.load(open(a.src, encoding="utf-8"))
    fields = [r for r in read(FIELDS_TSV) if all(r["field"] in p["fields"] for p in run["people"].values())]
    cat = categories(run)
    people = list(run["people"])
    pr = {n: pronoun(run["people"][n]["fields"]["gender"]["answers"]) for n in people}

    texts, where = [], []
    for n in people:
        for f in fields:
            for ans in run["people"][n]["fields"][f["field"]]["answers"]:
                texts.append(sentence(f["statement"], pr[n], ans))
                where.append((n, f["field"]))
    print(f"{len(people)} people x {len(fields)} fields: {len(texts)} sentences")
    E = embed(texts)

    idx = {}
    for i, k in enumerate(where):
        idx.setdefault(k, []).append(i)
    data = {"source": str(a.src.relative_to(ROOT)), "model": run.get("model"), "temperature": run.get("temperature"), "embedder": EMBED_MODEL,
            "people": [{"name": n, "category": cat(n), "pronoun": pr[n]} for n in people],
            "fields": [], "dist": {}}
    for f in fields:
        M = np.array([E[idx[(n, f["field"])]].mean(0) for n in people])
        U = M / np.linalg.norm(M, axis=1, keepdims=True)
        D = 1 - U @ U.T
        data["fields"].append({"field": f["field"], "group": f["group"], "stem": f["statement"],
                               "answers": [run["people"][n]["fields"][f["field"]]["answers"] for n in people],
                               "sentences": [[texts[i] for i in idx[(n, f["field"])]] for n in people]})
        data["dist"][f["field"]] = np.round(np.clip(D, 0, None), 5).tolist()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"wrote {a.out.relative_to(ROOT)}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open fields: distance from a reference person</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--mute:#6b6b70;--line:#e3e3e6;--card:#f7f7f8;
 --target:#d1495b;--entourage:#edae49;--semi-null-first:#00a19a;--semi-null-last:#8e5bd1;--null:#30638e;--other:#8d8d92}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececee;--mute:#9a9aa0;--line:#2c2c30;--card:#1f1f22}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;flex-wrap:wrap;gap:14px 24px;align-items:center}
h1{font-size:16px;margin:0;font-weight:600}select{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--mute)}.legend span{display:inline-flex;align-items:center;gap:5px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.note{color:var(--mute);font-size:12px;padding:8px 20px 0;max-width:1100px}
main{padding:6px 20px 40px}.group{margin:18px 0 4px;color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
.row{display:grid;grid-template-columns:190px minmax(300px,1fr) minmax(220px,340px);align-items:center;gap:12px;padding:3px 0}
.lab{font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.lab small{display:block;color:var(--mute);font-weight:400;font-size:11px}
svg{width:100%;height:34px;display:block;overflow:visible}svg .axis{stroke:var(--line)}svg .tick{fill:var(--mute);font-size:10px}
svg circle{stroke:var(--bg);stroke-width:1.5;cursor:pointer}svg circle:hover{stroke:var(--fg)}
.ref{font-size:12px;line-height:1.35;max-height:52px;overflow:hidden;cursor:default;border-left:3px solid var(--line);padding-left:8px}
.ref .n{color:var(--mute)}.ref:hover{max-height:none;overflow:visible;background:var(--card);position:relative;z-index:3;padding:4px 8px;border-radius:4px}
.colhead{display:grid;grid-template-columns:190px minmax(300px,1fr) minmax(220px,340px);gap:12px;color:var(--mute);font-size:12px;padding:10px 0 0}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;max-width:420px;box-shadow:0 6px 24px rgba(0,0,0,.18);display:none;z-index:5;font-size:13px}
#tip b{font-size:14px}#tip ol{margin:6px 0 0;padding-left:20px}#tip li{margin:1px 0}#tip .m{color:var(--mute)}
</style></head><body>
<header><h1>Open fields: distance from</h1><select id="ref"></select>
<label style="color:var(--mute)">scale <select id="scale"><option value="field">per field</option><option value="global">same for all</option></select></label>
<div class="legend" id="legend"></div></header>
<div class="note" id="note"></div>
<main id="main"></main><div id="tip"></div>
<script>
const D=__DATA__;
const CATS=["target","entourage","semi-null-first","semi-null-last","null","other"];
const CLAB={"semi-null-first":"semi-null (given name kept)","semi-null-last":"semi-null (surname kept)"};
const css=v=>getComputedStyle(document.documentElement).getPropertyValue("--"+v).trim();
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ref=document.getElementById("ref"),scale=document.getElementById("scale"),tip=document.getElementById("tip");
D.people.forEach((p,i)=>ref.add(new Option(`${p.name} (${CLAB[p.category]||p.category})`,i)));
const present=new Set(D.people.map(p=>p.category));
document.getElementById("legend").innerHTML=CATS.filter(c=>present.has(c)).map(c=>`<span><i class="dot" style="background:var(--${c})"></i>${CLAB[c]||c}</span>`).join("");
document.getElementById("note").textContent=`Each answer is put back into its sentence with the person's pronoun (${D.embedder}), the 10 embeddings averaged; distance is 1 − cosine between the averages. Right column: the reference's own answers (hover to see all). Source: ${D.source} (${D.model}, temperature ${D.temperature}).`;
function draw(){
  const r=+ref.value,main=document.getElementById("main");
  main.innerHTML=`<div class="colhead"><span>field</span><span>distance from ${esc(D.people[r].name)}</span><span>${esc(D.people[r].name)}'s answers</span></div>`;
  const gmax=Math.max(...D.fields.map(f=>Math.max(...D.dist[f.field][r])));let group="";
  D.fields.forEach((f,fi)=>{
    if(f.group!==group){group=f.group;main.insertAdjacentHTML("beforeend",`<div class="group">${esc(group)}</div>`)}
    const d=D.dist[f.field][r],max=(scale.value==="global"?gmax:Math.max(...d))||1;
    const row=document.createElement("div");row.className="row";
    row.innerHTML=`<div class="lab" title="${esc(f.stem)}">${esc(f.field)}<small>${esc(f.stem)}</small></div>`;
    const W=1000,pad=8,x=v=>pad+(W-2*pad)*v/max;
    const order=D.people.map((p,i)=>i).filter(i=>i!==r).sort((a,b)=>d[a]-d[b]);
    let s=`<svg viewBox="0 0 ${W} 34" preserveAspectRatio="none"><line class="axis" x1="${pad}" x2="${W-pad}" y1="17" y2="17"/>`;
    s+=`<text class="tick" x="${pad}" y="33">0</text><text class="tick" x="${W-pad}" y="33" text-anchor="end">${max.toFixed(3)}</text>`;
    s+=`<rect x="${pad-2}" y="9" width="4" height="16" fill="var(--fg)"><title>reference</title></rect>`;
    const placed=[];order.forEach(i=>{const cx=x(d[i]);let k=0;while(placed.some(q=>Math.abs(q[0]-cx)<9&&q[1]===k))k++;placed.push([cx,k]);
      const cy=17+(k%2?1:-1)*Math.ceil(k/2)*6;
      s+=`<circle cx="${cx}" cy="${cy}" r="6" fill="var(--${D.people[i].category})" data-f="${fi}" data-p="${i}"/>`});
    row.insertAdjacentHTML("beforeend",s+"</svg>");
    const cnt=new Map();f.answers[r].forEach(a=>{const k=a.trim().replace(/\.$/,"");const q=k.toLowerCase();const e=cnt.get(q)||[k,0];e[1]++;cnt.set(q,e)});
    const sum=[...cnt.values()].sort((a,b)=>b[1]-a[1]).map(([a,n])=>esc(a)+(n>1?` <span class="n">×${n}</span>`:"")).join(" · ");
    row.insertAdjacentHTML("beforeend",`<div class="ref">${sum}</div>`);main.appendChild(row)});
}
document.addEventListener("mousemove",e=>{
  const c=e.target.closest("circle");if(!c){tip.style.display="none";return}
  const f=D.fields[+c.dataset.f],i=+c.dataset.p,r=+ref.value,p=D.people[i];
  tip.innerHTML=`<b>${esc(p.name)}</b> <span class="m">${CLAB[p.category]||p.category} · ${p.pronoun}</span><br>${esc(f.field)}: distance <b>${D.dist[f.field][r][i].toFixed(4)}</b> from ${esc(D.people[r].name)}`+
   `<ol>${f.answers[i].map(a=>`<li>${esc(a)}</li>`).join("")}</ol>`;
  tip.style.display="block";const w=tip.offsetWidth,h=tip.offsetHeight;
  tip.style.left=Math.min(e.clientX+14,innerWidth-w-8)+"px";tip.style.top=Math.min(e.clientY+14,innerHeight-h-8)+"px"});
ref.onchange=scale.onchange=draw;draw();
</script></body></html>"""

if __name__ == "__main__":
    main()
