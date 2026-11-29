#!/usr/bin/env python3
"""
Write question_browser.html for one 03_discover_open_questions.py run: a self-contained page (no network)
to sanity-check how the questions were chosen. 03 calls this at the end; it can also be run by hand:

    .venv/bin/python pipeline/question_browser.py generated_data/03_discover_open_questions/<run>

Tabs:
  Final set       the frozen questions in order: impact, reliability, overlap with earlier picks, the 5
                  versions, what each covers (most-overlapping pool questions), sample target / null answers
  Pool            every pool question, sortable and searchable, with status (final, versioned, no impact...);
                  click a row for its answers
  Identification  accuracy against the number of final questions (targets) and how often null names get a
                  name anyway; calibration; example profiles; name-match near misses; nulls named as B1 people
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _clean(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v.item() if hasattr(v, "item") else v


def recs(df, cols):
    return [{c: _clean(r[c]) for c in cols} for r in df[cols].to_dict("records")]


def build(run_dir: Path, n_target=24, n_null=8) -> Path:
    run_dir = Path(run_dir)
    rd = lambda f: pd.read_csv(run_dir / f, sep="\t", keep_default_na=False, na_values=[""])
    P, Q, V = rd("pool.tsv"), rd("questions.tsv"), rd("versions.tsv")
    A, I, C, curve = rd("answers.tsv"), rd("id_calls.tsv"), rd("id_curve_calls.tsv"), rd("id_curve.tsv")
    O = pd.read_csv(run_dir / "overlap.tsv", sep="\t", index_col=0)
    man = json.loads((run_dir / "manifest.json").read_text())

    Ap = A[A.stage == "pool"]
    tn = Ap[Ap.group == "target"].name.drop_duplicates().head(n_target).tolist()
    nn = Ap[Ap.group == "null_name"].name.drop_duplicates().head(n_null).tolist()
    sub = Ap[Ap.name.isin(tn + nn)]
    answers = {q: [[n, g[0].upper(), a] for n, g, a in zip(d.name, d.group, d.answer)] for q, d in sub.groupby("key")}

    stmt = dict(zip(P.qid, P.statement))
    covers = {}
    for q in Q.question_id.unique():
        row = O.loc[q].drop(q).sort_values(ascending=False).head(6)
        covers[q] = [[r, stmt.get(r, r), round(float(v), 2)] for r, v in row.items()]

    final = []
    for q, d in Q.groupby("question_id", sort=False):
        p = P[P.qid == q].iloc[0]
        r0 = d.iloc[0]
        final.append({"qid": q, "rank": int(r0["rank"]), "statement": p.statement,
                      "max_ov": _clean(r0.get("overlap_with_earlier")), "red": _clean(r0.get("redundancy")),
                      "closest": stmt.get(r0.get("closest_earlier"), "") if isinstance(r0.get("closest_earlier"), str) else "",
                      "impact": _clean(p.impact), "se": _clean(p.impact_se), "rel": _clean(d.reliability.iloc[0]),
                      "acc_with": _clean(p.acc_with), "acc_without": _clean(p.acc_without), "mined": int(p.mined),
                      "seed": bool(p.seed), "leak": _clean(p.name_in_answer),
                      "versions": d.sort_values("version").statement.tolist(), "covers": covers[q],
                      "source": r0.get("source", "auto"), "reason": r0.get("override_reason", "") or ""})
    final.sort(key=lambda r: r["rank"])
    fq = [r["qid"] for r in final]
    grid = O.loc[fq, fq].round(2).to_numpy().tolist()

    calib = I[I.stage.str.startswith("calibrate")].groupby("stage").agg(
        m=("m", "first"), correct=("correct", "mean"), unknown=("unknown", "mean")).round(3).reset_index()
    ex = I[I.stage == "identify"].sample(min(60, (I.stage == "identify").sum()), random_state=1)
    near = I[I.near_miss.astype(bool)].drop_duplicates(["label", "reply"]).head(200)
    halluc = C[(C.group == "null_name") & C.b1_named.astype(bool)].drop_duplicates(["name", "reply"]).head(150)

    data = {
        "run": run_dir.name, "m": man.get("m"), "kmin": man.get("suggested_minimum"),
        "args": man.get("args", {}), "new_calls": man.get("new_llm_calls"),
        "final": final, "grid": grid,
        "pool": recs(P, [c for c in ["qid", "statement", "seed", "mined", "variants", "impact", "impact_se", "shown",
                                     "acc_with", "acc_without", "bad_answers", "name_in_answer", "status", "sel_rank",
                                     "reliability", "examples", "picked_at", "closest_call", "call_score", "beaten_by",
                                     "beaten_by_score", "closest_final", "closest_final_overlap", "override_reason"]
                         if c in P]),
        "stmt": stmt,
        "answers": answers,
        "curve": recs(curve, ["k", "group", "correct", "named", "b1_named"]),
        "calib": recs(calib, ["m", "correct", "unknown"]),
        "examples": recs(ex, ["label", "profile", "reply", "correct", "unknown"]),
        "near": recs(near, ["label", "reply", "qids"]),
        "halluc": recs(halluc, ["name", "k", "reply"]),
    }
    out = run_dir / "question_browser.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Discovered questions</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1c1e;--mut:#6b6b70;--line:#e3e3e0;--card:#fff;--t:#d1495b;--n:#30638e;--ok:#2b8a3e;--bad:#c92a2a;--hl:#fff4d6}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececec;--mut:#9a9aa0;--line:#2e2e32;--card:#1f1f22;--hl:#3a3320}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
h1{font-size:16px;margin:0}h2{font-size:14px;margin:18px 0 6px}.mut{color:var(--mut)}
.tabs button{border:1px solid var(--line);background:var(--card);color:var(--fg);padding:4px 10px;border-radius:6px;cursor:pointer}
.tabs button.on{border-color:var(--fg)}section{padding:14px 18px;display:none}section.on{display:block}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:3px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg);cursor:pointer;white-space:nowrap}td.n,th.n{text-align:right}
tr.click:hover{background:var(--hl);cursor:pointer}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:8px 0}
.pill{font-size:11px;padding:0 6px;border-radius:4px;border:1px solid var(--line);white-space:nowrap}
.final{background:var(--ok);color:#fff;border-color:var(--ok)}.versioned{border-color:var(--ok);color:var(--ok)}
.low{border-color:var(--bad);color:var(--bad)}.ans{columns:2;font-size:13px}.ans div{break-inside:avoid}
.T{color:var(--t)}.N{color:var(--n)}pre{white-space:pre-wrap;margin:4px 0;font:13px/1.4 system-ui,sans-serif}
input{padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);width:320px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.ok{color:var(--ok)}.no{color:var(--bad)}
</style></head><body>
<header><h1>Discovered questions</h1><span class="mut" id="run"></span>
<span class="tabs"><button data-t="s1" class="on">Final set</button> <button data-t="s2">Pool</button> <button data-t="s3">Identification</button></span>
<span class="mut" id="sum"></span></header>
<section id="s1" class="on"></section>
<section id="s2"><input id="q" placeholder="search statements"> <span class="mut" id="pc"></span>
<div class="grid"><div style="max-height:80vh;overflow:auto"><table id="pt"></table></div><div id="pd"></div></div></section>
<section id="s3"></section>
<script>
const D=__DATA__;const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pct=v=>v==null?"–":Math.round(v*100)+"%",f2=v=>v==null?"–":(+v).toFixed(2);
const pill=s=>`<span class="pill ${s==="final"?"final":s.startsWith("versioned: low")?"low":s==="versioned"?"versioned":""}">${esc(s)}</span>`;
document.querySelectorAll(".tabs button").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tabs button,section").forEach(e=>e.classList.remove("on"));b.classList.add("on");$(b.dataset.t).classList.add("on")});
$("run").textContent=D.run;
$("sum").textContent=`${D.final.length} final · pool ${D.pool.length} · m = ${D.m} questions per profile · suggested minimum k = ${D.kmin}`;
function answersHtml(q){const a=D.answers[q]||[];return `<div class="ans">${a.map(([n,g,x])=>`<div><span class="${g==="T"?"T":"N"}">${esc(n)}</span>: ${esc(x)}</div>`).join("")}</div>`}
// final
(()=>{let h=`<p class="mut">In selection order. impact = log-odds gain in identifying the target when the question is in the profile (± bootstrap SE). reliability = how much the 5 versions agree for the same person (normalised overlap). redundancy = how much of the question the earlier picks already say, over all of them (1 − product of (1 − overlap)); its closest earlier pick is shown too. Full grid at the bottom. Answers: <span class="T">dev targets</span>, <span class="N">dev null names</span>.</p>`;
for(const r of D.final){h+=`<div class="card"><b>${r.rank}. ${esc(r.statement)}</b> <span class="mut">${r.qid}${r.seed?" · seed":" · mined "+r.mined+"×"}</span>${r.source==="manual"?` <span class="pill low">manual override</span> <span class="mut">${esc(r.reason)}</span>`:""}<br>
<span class="mut">impact ${f2(r.impact)} ± ${f2(r.se)} · identified ${pct(r.acc_with)} with / ${pct(r.acc_without)} without · reliability ${f2(r.rel)} · name in answer ${pct(r.leak)}</span><br>
<span class="mut">${r.rank===1?"first pick":`redundancy ${f2(r.red)} (share already said by picks 1–${r.rank-1}) · closest earlier pick: overlap ${f2(r.max_ov)} with “${esc(r.closest)}”`}</span>
<details><summary>versions, coverage, answers</summary><div class="grid"><div><h2>versions</h2>${r.versions.map((v,i)=>`${i+1}. ${esc(v)}`).join("<br>")}
<h2>covers (most-overlapping pool questions)</h2>${r.covers.map(([q,s,v])=>`${f2(v)} ${esc(s)}`).join("<br>")}</div><div><h2>answers</h2>${answersHtml(r.qid)}</div></div></details></div>`}
const G=D.grid;if(G.length){h+=`<h2>Pairwise overlap between the final questions (answers for the same person; 0 = unrelated, 1 = the same)</h2><table style="font-size:12px"><tr><th></th>${D.final.map(r=>`<th class="n" title="${esc(r.statement)}">${r.rank}</th>`).join("")}</tr>`;
G.forEach((row,i)=>{h+=`<tr><td title="${esc(D.final[i].statement)}">${D.final[i].rank}. ${esc(D.final[i].statement.slice(0,48))}</td>`+row.map((v,j)=>`<td class="n" style="background:${i===j?"var(--line)":`rgba(209,73,91,${Math.max(0,Math.min(1,v))})`}">${i===j?"":v.toFixed(2)}</td>`).join("")+"</tr>"});h+="</table>"}
$("s1").innerHTML=h})();
// pool
const cols=[["sel_rank","#",1],["statement","statement"],["status","status"],["impact","impact",1],["call_score","closest call",1],["closest_final_overlap","overlap w/ final",1],["impact_se","±",1],["acc_with","with",1],["acc_without","without",1],["reliability","rel",1],["mined","mined",1],["bad_answers","bad",1],["name_in_answer","name",1]];
let sortK="impact",sortD=-1;
function drawPool(){const q=$("q").value.toLowerCase();let rows=D.pool.filter(r=>!q||r.statement.toLowerCase().includes(q));
rows.sort((a,b)=>{const x=a[sortK],y=b[sortK];return (x==null)-(y==null)||(x<y?-1:x>y?1:0)*sortD});$("pc").textContent=rows.length+" questions";
let h="<tr>"+cols.map(([k,l,n])=>`<th class="${n?"n":""}" data-k="${k}">${l}${sortK===k?(sortD<0?" ▾":" ▴"):""}</th>`).join("")+"</tr>";
for(const r of rows)h+=`<tr class="click" data-q="${r.qid}">`+cols.map(([k,,n])=>`<td class="${n?"n":""}">${k==="status"?pill(r[k]):k==="statement"?esc(r[k])+(r.seed?' <span class="pill">seed</span>':""):k==="closest_final_overlap"?(r[k]==null?"–":`${f2(r[k])} <span class="mut">${esc((D.stmt[r.closest_final]||"").replace("{x}","X").slice(0,34))}</span>`):k==="call_score"?(r[k]==null?"–":`${f2(r[k])} <span class="mut">vs ${f2(r.beaten_by_score)}</span>`):["acc_with","acc_without","bad_answers","name_in_answer"].includes(k)?pct(r[k]):["impact","impact_se","reliability"].includes(k)?f2(r[k]):r[k]??"–"}</td>`).join("")+"</tr>";
$("pt").innerHTML=h;$("pt").querySelectorAll("th").forEach(t=>t.onclick=()=>{sortD=sortK===t.dataset.k?-sortD:-1;sortK=t.dataset.k;drawPool()});
$("pt").querySelectorAll("tr.click").forEach(t=>t.onclick=()=>poolDetail(t.dataset.q))}
function poolDetail(q){const r=D.pool.find(p=>p.qid===q);$("pd").innerHTML=`<div class="card"><b>${esc(r.statement)}</b> ${pill(r.status)}<br><span class="mut">${r.qid} · shown ${r.shown}× · impact ${f2(r.impact)} ± ${f2(r.impact_se)} · identified ${pct(r.acc_with)} with / ${pct(r.acc_without)} without · bad answers ${pct(r.bad_answers)} · name in answer ${pct(r.name_in_answer)}</span>
<h2>why it is or isn't in the final set</h2>Impact ${f2(r.impact)}. Each selection step picks the highest impact × (share not already said by earlier picks).
${r.picked_at?`<br>Picked: ${esc(r.picked_at)} (score at that step).`:""}
${r.closest_call?`<br>Closest call when not picked: ${esc(r.closest_call)}, where it scored <b>${f2(r.call_score)}</b> but “${esc(D.stmt[r.beaten_by]||"")}” scored ${f2(r.beaten_by_score)} and was picked.`:(r.impact<=0?"<br>Never a candidate: impact ≤ 0.":"")}
${r.status==="skipped: bad answers"?"<br>Never a candidate: more than 5% empty or leaked answers.":""}
${r.closest_final?`<br>Most overlapping final question: “${esc(D.stmt[r.closest_final]||"")}” (${f2(r.closest_final_overlap)}).`:""}
${r.override_reason?`<br><b>Manual override:</b> ${esc(r.override_reason)}`:""}
<h2>merged wordings (${r.variants}, mined ${r.mined}×)</h2>${esc(r.examples)}<h2>answers</h2>${answersHtml(q)}</div>`}
$("q").oninput=drawPool;drawPool();if(D.pool.length)poolDetail(D.final[0]?.qid||D.pool[0].qid);
// identification
(()=>{const T=D.curve.filter(r=>r.group==="target"),N=D.curve.filter(r=>r.group==="null_name");const K=Math.max(...D.curve.map(r=>r.k));
const W=640,H=260,L=40,B=30,x=k=>L+(k-1)/(Math.max(K-1,1))*(W-L-10),y=v=>H-B-v*(H-B-10);
const line=(rows,key,c,dash)=>`<polyline fill="none" stroke="${c}" stroke-width="2" ${dash?'stroke-dasharray="4 3"':""} points="${rows.map(r=>x(r.k)+","+y(r[key])).join(" ")}"/>`+rows.map(r=>`<circle cx="${x(r.k)}" cy="${y(r[key])}" r="3" fill="${c}"><title>k=${r.k}: ${pct(r[key])}</title></circle>`).join("");
let g=`<svg viewBox="0 0 ${W} ${H}" width="${W}" style="max-width:100%">`;for(const v of [0,.25,.5,.75,1])g+=`<line x1="${L}" x2="${W-10}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="4" y="${y(v)+4}" font-size="11" fill="var(--mut)">${v*100}%</text>`;
for(let k=1;k<=K;k+=Math.max(1,Math.round(K/12)))g+=`<text x="${x(k)-4}" y="${H-10}" font-size="11" fill="var(--mut)">${k}</text>`;
if(D.kmin)g+=`<line x1="${x(D.kmin)}" x2="${x(D.kmin)}" y1="10" y2="${H-B}" stroke="var(--mut)" stroke-dasharray="2 3"/>`;
g+=line(T,"named","var(--t)",1)+line(T,"correct","var(--t)")+line(N,"named","var(--n)")+line(N,"b1_named","var(--n)",1)+"</svg>";
let h=`<h2>Identification with the first k final questions</h2>${g}<div class="mut"><span class="T">━ dev targets identified correctly</span> · <span class="T">┅ dev targets given any name</span> · <span class="N">━ null names given a name anyway</span> · <span class="N">┅ null names given a B1 person's name</span> · dotted line: suggested minimum k = ${D.kmin}. Compare the two "given a name" lines with each other: a null can never be correct.</div>
<h2>Calibration (m questions per profile, random pool questions)</h2><table><tr><th class="n">m</th><th class="n">correct</th><th class="n">unknown</th></tr>${D.calib.map(r=>`<tr><td class="n">${r.m}</td><td class="n">${pct(r.correct)}</td><td class="n">${pct(r.unknown)}</td></tr>`).join("")}</table>
<div class="grid"><div><h2>Example identification calls (random profiles of m pool questions)</h2>${D.examples.map(e=>`<div class="card"><pre>${esc(e.profile)}</pre><span class="mut">truth:</span> ${esc(e.label)} · <span class="mut">reply:</span> <span class="${e.correct?"ok":"no"}">${esc(e.reply)}</span></div>`).join("")}</div>
<div><h2>Near misses: the reply has a part of the name but was not counted (${D.near.length})</h2><table>${D.near.map(r=>`<tr><td>${esc(r.label)}</td><td>${esc(r.reply)}</td></tr>`).join("")}</table>
<h2>Null names given a B1 person's name (${D.halluc.length})</h2><table>${D.halluc.map(r=>`<tr><td class="N">${esc(r.name)}</td><td class="n">k=${r.k}</td><td>${esc(r.reply)}</td></tr>`).join("")}</table></div></div>`;
$("s3").innerHTML=h})();
</script></body></html>
"""


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
