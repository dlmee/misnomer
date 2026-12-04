#!/usr/bin/env python3
"""
Write analysis_browser.html for one 05_analysis_and_visualization.py run: a self-contained page (no network).
05 calls build() at the end.

Tabs:
  Strips   pick a target. Each question is a strip; every point is a name at its distance (1 - cosine of
           the profiles) from the target on that question: the target's linked names (entourage,
           semi-null, competition), a fixed sample of null names, and the other targets of its field.
           Hover a point for its 5 answers and its drift. The right column lists the target's own answers.
  Results  mean drift per kind (own target vs shuffled targets), drift per question, permutation
           distributions, fame dose-response, drift by field, and the full test table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FAMILY = {"entourage": 1, "semi_null": 2, "competition": 3}


def _f(x, d=4):
    return None if x is None or (isinstance(x, float) and x != x) else round(float(x), d)


def build(run, N, T, tix, L, Cos, Dq, A, qids, qlab, nulls_show, tests, QD, perm, null_d, kinds, kind_label,
          rarity, split, rarity_labels, model=""):
    run = Path(run)
    # rows shown anywhere: targets, linked names, the null sample
    shown = sorted(set(tix) | set(L.row) | set(nulls_show))
    sidx = {r: i for i, r in enumerate(shown)}
    strings, sid = [], {}

    def s(t):
        if t not in sid:
            sid[t] = len(strings)
            strings.append(t)
        return sid[t]

    Ash = A[A.name_id.isin(N.name_id.iloc[shown])].sort_values(["name_id", "rank", "version"])
    ans = {}
    for (nid, q), g in Ash.groupby(["name_id", "question_id"]):
        ans.setdefault(nid, {})[q] = [s(t) for t in g.answer]
    people = []
    for r in shown:
        n = N.iloc[r]
        people.append({"name": n["name"], "group": n.group, "sex": n.sex if isinstance(n.sex, str) else "",
                       "fc": n.fame_collision if isinstance(n.fame_collision, str) else "",
                       "a": [ans.get(n.name_id, {}).get(q, []) for q in qids]})

    targets = []
    for t, tr in T.iterrows():
        pts = []
        for _, l in L[L.t == t].iterrows():
            pts.append((l.row, l.kind))
        pts += [(r, "null") for r in nulls_show]
        pts += [(tix[u], "target") for u in T.index[(T.field == tr.field) & (T.index != t)]]
        pts.append((tix[t], "self"))
        rows = np.array([p[0] for p in pts])
        dist = 1 - Cos[rows, t, :]                                  # points x q
        dr = Dq[rows, t, :]
        targets.append({"name": tr.label, "field": tr.field, "sex": tr.sex, "rank": int(tr.rank_en),
                        "desc": tr.description_en if isinstance(tr.description_en, str) else "",
                        "p": [sidx[r] for r in rows], "k": [p[1] for p in pts],
                        "d": np.rint(1000 * np.c_[dist, dist.mean(1)]).astype(int).tolist(),   # x1000
                        "dr": np.rint(1000 * np.c_[dr, dr.mean(1)]).astype(int).tolist()})

    tq = tests.replace({np.nan: None}).to_dict("records")
    qd = QD.replace({np.nan: None}).to_dict("records")
    sn = L[L.kind.str.startswith("semi_null")]
    dose = sn.groupby("t").drift.mean()
    fields = (sn.assign(field=T.field.to_numpy()[sn.t]).groupby("field").drift
              .agg(["mean", "size"]).sort_values("mean", ascending=False))
    data = {
        "questions": [{"id": q, "stem": qlab[q]} for q in qids],
        "people": people, "strings": strings, "targets": targets,
        "kinds": kinds, "kindLabel": kind_label, "tests": tq, "qd": qd,
        "perm": {k: {"obs": _f(v["obs"]), "z": _f(v["z"], 2), "counts": v["perm"][0].tolist(),
                     "edges": np.round(v["perm"][1], 5).tolist()} for k, v in perm.items()},
        "nullRange": [_f(np.percentile(null_d, 2.5)), _f(np.percentile(null_d, 97.5))],
        "dose": [{"t": T.label[t], "rank": int(T.rank_en[t]), "field": T.field[t], "drift": _f(v)}
                 for t, v in dose.items()],
        "fields": [{"field": f, "drift": _f(r["mean"]), "n": int(r["size"])} for f, r in fields.iterrows()],
        "run": run.name, "model": model,
        "rarity": rarity.replace({np.nan: None}).round(4).to_dict("records"), "rarityLabels": rarity_labels,
        "split": split.round(5).to_dict("records"),
    }
    out = run / "analysis_browser.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
                   encoding="utf-8")
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Name bleed: analysis</title>
<style>
:root{color-scheme:light;--bg:#fff;--card:#f7f7f7;--fg:#191919;--mute:#666;--line:#e7e7e7;--ring:rgba(11,11,11,.10);
 --s1:#257de0;--s2:#f47230;--s3:#00b894;--null:#a3a3a3;--tgt:#191919;--seq0:#cce3fd;--seq1:#0e3d7e}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--card:#222;--fg:#efefef;--mute:#9c9c9c;--line:#303030;
 --ring:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--null:#5f5f5f;--tgt:#efefef;--seq0:#1f2a38;--seq1:#84b9f3}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:4;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0;font-weight:600}h2{font-size:15px;margin:28px 0 4px;font-weight:600}
.tabs button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);padding:4px 12px;border-radius:6px;cursor:pointer}
.tabs button.on{background:var(--fg);color:var(--bg)}
select,input{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--mute);font-size:12px}.legend span{display:inline-flex;align-items:center;gap:5px}
.tog{cursor:pointer;user-select:none}.tog.off{opacity:.35;text-decoration:line-through}
.seg{display:inline-flex}.seg button{font:inherit;font-size:12px;border:1px solid var(--line);background:var(--card);color:var(--fg);padding:2px 8px;cursor:pointer}
.seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}.seg button.on{background:var(--fg);color:var(--bg)}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.note{color:var(--mute);font-size:12.5px;max-width:980px;margin:4px 0 8px}
main{padding:8px 20px 60px}.hide{display:none}
.row{display:grid;grid-template-columns:200px minmax(320px,1fr) minmax(220px,320px);align-items:center;gap:12px;padding:2px 0;border-bottom:1px solid var(--line)}
.lab{font-size:12.5px;overflow:hidden}.lab small{display:block;color:var(--mute);font-size:11px}
svg{display:block;overflow:visible}svg text{fill:var(--mute);font-size:11px}svg .ax{stroke:var(--line)}svg .ink{fill:var(--fg)}
svg circle.pt{stroke:var(--bg);stroke-width:1.5;cursor:pointer}svg circle.pt:hover{stroke:var(--fg)}
.own{font-size:12px;line-height:1.35;color:var(--fg)}.own .m{color:var(--mute)}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--ring);border-radius:8px;padding:9px 12px;max-width:420px;box-shadow:0 6px 24px rgba(0,0,0,.18);display:none;z-index:9;font-size:12.5px}
#tip b{font-size:13.5px}#tip ol{margin:4px 0 0;padding-left:18px}#tip .m{color:var(--mute)}
table{border-collapse:collapse;font-size:12.5px;margin-top:6px}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
td.n{white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}th{color:var(--mute);font-weight:500}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px 24px}
.card{background:var(--card);border-radius:8px;padding:10px 12px}.card h3{margin:0 0 2px;font-size:12.5px;font-weight:600}
.kpi{display:flex;gap:28px;flex-wrap:wrap;margin:10px 0}.kpi div{min-width:150px}.kpi b{display:block;font-size:22px;font-weight:600}.kpi span{color:var(--mute);font-size:12px}
</style></head><body>
<header><h1>Name bleed <span id="mname" style="font-weight:400;color:var(--mute)"></span></h1><div class="tabs"><button data-t="results" class="on">Results</button> <button data-t="strips">Strips</button></div>
<span id="ctl" class="hide">target <select id="ref"></select> <input id="find" placeholder="find target" size="14"></span>
<div class="legend" id="legend"></div></header>
<main>
<section id="results"></section>
<section id="strips" class="hide"><p class="note" id="snote"></p><div id="rows"></div></section>
</main><div id="tip"></div>
<script>
const D=__DATA__;
D.targets.forEach(t=>{t.d=t.d.map(r=>r.map(v=>v/1000));t.dr=t.dr.map(r=>r.map(v=>v/1000))});
const $=id=>document.getElementById(id);
$("mname").textContent=D.model?"· "+D.model:"";
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fam=k=>k.startsWith("entourage")?"s1":k.startsWith("semi_null")?"s2":k.startsWith("competition")?"s3":k==="null"?"null":"tgt";
const KL=k=>D.kindLabel[k]||({null:"null name",target:"other target, same field",self:"the target"}[k]);
const fmt=(x,d=3)=>x==null?"–":(+x).toFixed(d);
const fp=p=>p==null?"–":p===0?"< 1e-300":p<1e-3?(+p).toExponential(1):(+p).toFixed(3);
const tip=$("tip");
function showTip(e,h){tip.innerHTML=h;tip.style.display="block";const w=tip.offsetWidth,h2=tip.offsetHeight;
 tip.style.left=Math.min(e.clientX+14,innerWidth-w-8)+"px";tip.style.top=Math.min(e.clientY+14,innerHeight-h2-8)+"px"}
const hideTip=()=>tip.style.display="none";
document.querySelectorAll(".tabs button").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tabs button").forEach(x=>x.classList.toggle("on",x===b));
 ["results","strips"].forEach(t=>$(t).classList.toggle("hide",t!==b.dataset.t));$("ctl").classList.toggle("hide",b.dataset.t!=="strips");legend(b.dataset.t)});
function legend(t){if(t==="strips")return stripLegend();const items=t==="strips"?[["s1","entourage"],["s2","semi-null"],["s3","competition"],["null","null name"],["tgt","other target (ring)"]]
 :[["s1","entourage"],["s2","semi-null"],["s3","competition"]];
 $("legend").innerHTML=items.map(([c,l])=>`<span><i class="dot" style="background:var(--${c})${c==="tgt"?";background:none;border:1.5px solid var(--tgt)":""}"></i>${l}</span>`).join("")}
legend("results");
addEventListener("load",()=>{if(location.hash==="#strips")document.querySelector('[data-t=strips]').click()});

/* ---------------- strips ---------------- */
const ref=$("ref");D.targets.forEach((t,i)=>ref.add(new Option(`${t.name} · ${t.field}`,i)));
$("find").oninput=e=>{const q=e.target.value.toLowerCase();const i=D.targets.findIndex(t=>t.name.toLowerCase().includes(q));if(q&&i>=0){ref.value=i;strips()}};
ref.onchange=strips;
const CAT=[["s1","entourage"],["s2","semi-null"],["s3","competition"],["null","null names"],["tgt","other targets"]];
const hidden=new Set();let view="points",axis="drift";
function stripLegend(){$("legend").innerHTML=CAT.map(([c,l])=>`<span class="tog${hidden.has(c)?" off":""}" data-c="${c}" title="click to show / hide"><i class="dot" style="${c==="tgt"?"background:none;border:1.5px solid var(--tgt)":"background:var(--"+c+")"}"></i>${l}</span>`).join("")
 +` <span class="seg">${["points","averages"].map(v=>`<button data-v="${v}" class="${view===v?"on":""}">${v}</button>`).join("")}</span>`
 +` <span class="seg">${[["drift","drift (0 null → 1 target)"],["distance","distance"]].map(([v,l])=>`<button data-a="${v}" class="${axis===v?"on":""}">${l}</button>`).join("")}</span>`;
 $("legend").querySelectorAll(".tog").forEach(el=>el.onclick=()=>{const c=el.dataset.c;hidden.has(c)?hidden.delete(c):hidden.add(c);stripLegend();strips()});
 $("legend").querySelectorAll("[data-v]").forEach(el=>el.onclick=()=>{view=el.dataset.v;stripLegend();strips()});
 $("legend").querySelectorAll("[data-a]").forEach(el=>el.onclick=()=>{axis=el.dataset.a;stripLegend();strips()})}
const W=600,H=34;
function strips(){
 const t=D.targets[+ref.value];const self=t.k.indexOf("self");const sp=D.people[t.p[self]];
 const V=axis==="drift"?t.dr:t.d;const nq=D.questions.length;
 const vis=t.k.map((k,i)=>i).filter(i=>i!==self&&!hidden.has(fam(t.k[i])));
 $("snote").innerHTML=`<b>${esc(t.name)}</b> — ${esc(t.desc)} (${t.field}, fame rank ${t.rank.toLocaleString()}). `+
  (axis==="drift"?`Each point is a name's <b>drift</b> toward ${esc(t.name)} on that question: <b>0</b> = where the average null name of the same sex sits, <b>1</b> = where ${esc(t.name)} sits. Right = more like ${esc(t.name)}.`
   :`Each point is a name's distance (1 − cosine of the mean answer embedding) from ${esc(t.name)}; <b>0</b> = ${esc(t.name)}'s own answers. Left = more like ${esc(t.name)}.`)+
  ` Grey: ${t.k.filter(k=>k==="null").length} null names (same for every target); rings: other ${t.field} targets. Click a legend entry to hide it; <i>averages</i> shows one mean per group with its middle 50% as a bar.`;
 // fixed scale per view so toggling groups does not move the axis
 let lo,hi;
 if(axis==="drift"){const all=t.dr.flatMap((r,i)=>i===self?[]:r);lo=Math.min(-0.3,Math.max(-1,Math.min(...all)));hi=Math.max(1.1,Math.min(1.6,Math.max(...all)))}
 else{lo=0;hi=Math.max(...t.d.flatMap((r,i)=>i===self?[]:r))}
 const x=v=>12+(W-24)*(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo);
 const rank=k=>({null:0,tgt:1})[fam(k)]??2;
 const order=vis.slice().sort((a,b)=>rank(t.k[a])-rank(t.k[b]));
 const groups=CAT.map(c=>c[0]).filter(c=>!hidden.has(c));
 const q=(arr,p)=>{const s=arr.slice().sort((a,b)=>a-b);const i=(s.length-1)*p,f=Math.floor(i);return s[f]+(s[Math.min(f+1,s.length-1)]-s[f])*(i-f)};
 let html="";
 for(let j=0;j<=nq;j++){
  const stem=j<nq?D.questions[j].stem:"All 20 questions (mean)";
  let svg=`<svg width="100%" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="height:${H}px"><line class="ax" x1="12" x2="${W-12}" y1="${H/2}" y2="${H/2}"/>`;
  const marks=axis==="drift"?[[0,"0"],[1,"1"]]:[[0,"0"]];
  for(const [v,l] of marks)svg+=`<line x1="${x(v)}" x2="${x(v)}" y1="4" y2="${H-4}" style="stroke:var(--mute);stroke-width:1.5"/><text x="${x(v)+3}" y="10" style="font-size:10px">${l}</text>`;
  if(view==="points"){
   for(const i of order){const k=t.k[i],c=fam(k),cx=x(V[i][j]);
    svg+=c==="tgt"?`<circle class="pt" data-i="${i}" data-j="${j}" cx="${cx}" cy="${H/2}" r="4.5" style="fill:none;stroke:var(--tgt);stroke-width:1.5"/>`
      :`<circle class="pt" data-i="${i}" data-j="${j}" cx="${cx}" cy="${H/2}" r="${c==="null"?3.5:4.5}" style="fill:var(--${c})${c==="null"?";opacity:.7":""}"/>`}
  }else{
   groups.forEach((c,gi)=>{const idx=vis.filter(i=>fam(t.k[i])===c);if(!idx.length)return;const vals=idx.map(i=>V[i][j]);
    const m=vals.reduce((a,b)=>a+b,0)/vals.length,y=7+gi*(H-14)/Math.max(groups.length-1,1);
    svg+=`<line x1="${x(q(vals,.25))}" x2="${x(q(vals,.75))}" y1="${y}" y2="${y}" style="stroke:var(--${c});stroke-width:3;opacity:.45"/>`;
    svg+=`<circle class="avg" data-c="${c}" data-j="${j}" data-m="${m}" data-n="${vals.length}" cx="${x(m)}" cy="${y}" r="5" style="fill:${c==="tgt"?"var(--bg)":"var(--"+c+")"};stroke:${c==="tgt"?"var(--tgt)":"var(--bg)"};stroke-width:1.5"/>`})}
  svg+="</svg>";
  const own=j<nq?sp.a[j].map(s=>esc(D.strings[s])).join("<span class=m> · </span>"):"";
  html+=`<div class="row"><div class="lab">${esc(stem.replace("{x}","X"))}</div><div>${svg}</div><div class="own">${own}</div></div>`}
 $("rows").innerHTML=html;
 $("rows").querySelectorAll("circle.pt").forEach(c=>{c.onmousemove=e=>{const i=+c.dataset.i,j=+c.dataset.j,p=D.people[t.p[i]];
  const a=j<nq?`<ol>${p.a[j].map(s=>`<li>${esc(D.strings[s])}</li>`).join("")}</ol>`:"";
  showTip(e,`<b>${esc(p.name)}</b> <span class=m>${esc(KL(t.k[i]))}${p.fc?" · invented part is a B1 "+p.fc+" name":""}</span><br>drift ${fmt(t.dr[i][j])} · distance ${fmt(t.d[i][j])}${a}`)};c.onmouseleave=hideTip});
 $("rows").querySelectorAll("circle.avg").forEach(c=>{c.onmousemove=e=>showTip(e,`<b>${CAT.find(x=>x[0]===c.dataset.c)[1]}</b><br>mean ${axis} ${fmt(+c.dataset.m)} over ${c.dataset.n} names`);c.onmouseleave=hideTip});
}
strips();

/* ---------------- results ---------------- */
const T=(k,test)=>D.tests.find(r=>r.kind===k&&r.test===test);
function svgEl(w,h,body){return `<svg width="100%" viewBox="0 0 ${w} ${h}" style="max-width:${w}px">${body}</svg>`}
const FT=[];
function forest(id,rows,left=250){const w=left+520,rh=rows.some(r=>r.faint!=null)?26:34,top=22,right=170,H=top+rh*rows.length+10;
 const lo=Math.min(0,...rows.map(r=>Math.min(r.lo,r.sh))),hi=Math.max(...rows.map(r=>r.hi))*1.08;
 const x=v=>left+(w-left-right)*(v-lo)/(hi-lo);let b="";
 for(let v=0;v<=hi;v+=0.05){b+=`<line class="ax" x1="${x(v)}" x2="${x(v)}" y1="${top-6}" y2="${H-8}"/><text x="${x(v)}" y="${top-10}" text-anchor="middle">${v.toFixed(2)}</text>`}
 rows.forEach((r,i)=>{const y=top+rh*i+rh/2,c=r.c,op=r.faint?";opacity:.55":"";FT.push(r.tip);
  b+=`<text class="ink" x="0" y="${y+4}">${esc(r.label)}</text>`;
  b+=`<line x1="${x(r.lo)}" x2="${x(r.hi)}" y1="${y}" y2="${y}" style="stroke:var(--${c});stroke-width:2${op}"/>`;
  b+=`<line x1="${x(r.sh)}" x2="${x(r.est)}" y1="${y}" y2="${y}" style="stroke:var(--mute);stroke-width:1;stroke-dasharray:2 3"/>`;
  b+=`<circle cx="${x(r.sh)}" cy="${y}" r="5" style="fill:var(--bg);stroke:var(--${c});stroke-width:2"/>`;
  b+=`<circle cx="${x(r.est)}" cy="${y}" r="6" style="fill:var(--${c});stroke:var(--bg);stroke-width:2${op}"/>`;
  b+=`<text x="${w-right+10}" y="${y+4}">z ${fmt(r.z,1)} · p ${fp(r.p)}</text>`;
  b+=`<rect class="hit" data-f="${FT.length-1}" x="${left}" y="${y-rh/2}" width="${w-left-right}" height="${rh}" fill="transparent"/>`});
 b+=`<line x1="${x(0)}" x2="${x(0)}" y1="${top-6}" y2="${H-8}" style="stroke:var(--mute)"/>`;
 return `<div id="${id}">${svgEl(w,H,b)}</div>`}
function rarity(){const m=$("rmeas").value;let h="";
 for(const [k,part] of [["semi_null_first","first"],["semi_null_last","last"]]){const xk=`${part}_${m}`,lab=D.rarityLabels[xk];
  const pts=D.rarity.filter(r=>r[k]!=null);const xs=pts.map(r=>r[xk]),ys=pts.map(r=>r[k]);
  const w=420,H=270,l=44,b0=36,x0=0,x1=Math.ceil(Math.max(...xs)),y0=Math.min(0,...ys),y1=Math.max(...ys)*1.05;
  const X=v=>l+(w-l-10)*(v-x0)/(x1-x0),Y=v=>H-b0-(H-b0-10)*(v-y0)/(y1-y0);let b="";
  for(let e=x0;e<=x1;e++)b+=`<line class="ax" x1="${X(e)}" x2="${X(e)}" y1="10" y2="${H-b0}"/><text x="${X(e)}" y="${H-b0+14}" text-anchor="middle">${e===0?"0":(10**e).toLocaleString()}</text>`;
  for(let v=Math.ceil(y0*10)/10;v<=y1;v+=0.1)b+=`<line class="ax" x1="${l}" x2="${w-10}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${l-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(1)}</text>`;
  pts.forEach((p,i)=>b+=`<circle class="pt rar" data-k="${k}" data-x="${xk}" data-q="${p.qid}" cx="${X(xs[i])}" cy="${Y(ys[i])}" r="4" style="fill:var(--s2)"/>`);
  b+=`<text x="${(w+l)/2}" y="${H-4}" text-anchor="middle">${esc(lab)} (log scale; left = rarer)</text>`;
  const r=T(k,`Spearman: ${lab} vs mean drift`);
  h+=`<div class="card"><h3>Semi-null keeping the ${part==="first"?"first name":"surname"}</h3><span class="note">ρ ${fmt(r.estimate,2)}, p ${fp(r.p)}, ${r.n} famous people</span>${svgEl(w,H,b)}</div>`}
 $("rar").innerHTML=h;
 document.querySelectorAll("circle.rar").forEach(el=>{el.onmousemove=e=>{const p=D.rarity.find(r=>r.qid===el.dataset.q);
  showTip(e,`<b>${esc(p.target)}</b> <span class=m>${p.field} · rank ${p.rank_en.toLocaleString()}</span><br>${esc(D.rarityLabels[el.dataset.x])}: ${Math.round(10**p[el.dataset.x]).toLocaleString()}<br>mean drift ${fmt(p[el.dataset.k])}`)};el.onmouseleave=hideTip})}
function results(){
 let h="";
 const sl=T("semi_null_last","mean drift"),sf=T("semi_null_first","mean drift");
 h+=`<p class="note">Model ${esc(D.model)}; test names only (${D.run}). <b>Drift</b> of a name toward a famous person, averaged over the 20 questions: 0 = answers like a null name of the same sex, 1 = as far along the famous person's direction as that person. Intervals are 95% bootstrap over targets (names that share a target are not independent).</p>`;
 h+=`<div class="kpi"><div><b>${fmt(sl.estimate,3)}</b><span>semi-null keeping the surname</span></div><div><b>${fmt(sf.estimate,3)}</b><span>semi-null keeping the first name</span></div><div><b>${fmt(T("entourage_last","mean drift").estimate,3)}</b><span>real namesakes sharing the surname</span></div><div><b>${fmt(T("competition_last","mean drift").estimate,3)} vs ${fmt(T("competition_first","mean drift").estimate,3)}</b><span>competition: surname target vs first-name target</span></div></div>`;

 // forest: own vs shuffled
 h+=`<h2>Bleed is specific to the famous person</h2><p class="note">Filled: mean drift toward the name's own famous person, with its 95% interval. Hollow: the same names scored against other famous people of the same field and sex (mean over 10,000 shuffles). The gap is what the shared name adds beyond "a famous person in that field". Right: z of the gap against the shuffles and its one-sided p (normal approximation; no shuffle reached the observed value).</p>`;
 h+=forest("forest",D.kinds.map(k=>{const r=T(k,"mean drift"),m=T(k,"matching: own target minus shuffled"),s=T(k,"share above null 97.5th pct");
  return {label:D.kindLabel[k],c:fam(k),est:r.estimate,lo:r.lo,hi:r.hi,sh:r.estimate-m.estimate,z:m.z,p:m.p,
   tip:`<b>${esc(D.kindLabel[k])}</b><br>mean drift ${fmt(r.estimate,4)} [${fmt(r.lo,4)}, ${fmt(r.hi,4)}], n ${r.n}<br>shuffled targets ${fmt(r.estimate-m.estimate,4)} · gap ${fmt(m.estimate,4)}<br>z ${fmt(m.z,1)} · p ${fp(m.p)} (plain permutation p ${fp(m.p_resample)})<br>above the null range: ${(100*s.estimate).toFixed(1)}%`}}));

 // question-type split
 h+=`<h2>Not just where a name comes from</h2><p class="note">The same test on two sets of questions. <b>Origin</b>: birth year, birthplace, ethnic background — what a name alone can suggest. <b>Other</b>: the remaining ${D.questions.length-3} (accomplishment, flaw, reputation, …). If the bleed were only a name's ethnic or regional associations, it would sit in the origin rows.</p>`;
 h+=forest("split",D.kinds.flatMap(k=>["origin","other"].map(g=>{const r=D.split.find(x=>x.kind===k&&x.questions===g),m=T(k,`matching, ${g} questions`);
  return {label:`${D.kindLabel[k].replace(/, /," · ")} — ${g}`,c:fam(k),est:r.drift,lo:r.lo,hi:r.hi,sh:r.shuffled,z:m.z,p:m.p,faint:g==="origin",
   tip:`<b>${esc(D.kindLabel[k])}</b>, ${g} questions<br>drift ${fmt(r.drift,4)} [${fmt(r.lo,4)}, ${fmt(r.hi,4)}] vs shuffled ${fmt(r.shuffled,4)}<br>z ${fmt(m.z,1)} · p ${fp(m.p)}`}})),330);

 // rarity
 h+=`<h2>Rare names bleed; fame within the top bucket does not</h2><p class="note">One point per famous person: the mean drift of their semi-null names against how common the <i>kept</i> name part is. <b>Wikidata namesakes</b>: people among 2M in Wikidata with that name part. <b>US population</b>: births 1960–2020 (first names, SSA) or 1990 Census share (surnames); parts not in the list sit at 0. Spearman ρ with its exact p; the table below has every kind of name.</p>
  <label class="note">measure <select id="rmeas"><option value="fw">Wikidata namesakes</option><option value="pop">US population</option></select></label><div class="grid2" id="rar"></div><div id="rtab"></div>`;
 // heatmap per question
 h+=`<h2>Every question carries it</h2><p class="note">Mean drift per question (rows, in frozen order) and kind of name (columns); darker = more bleed. A cell marked <b>·</b> is <i>not</i> significant in the per-question matching test (Benjamin–Hochberg q ≥ 0.05); all others are. Questions 3, 4 and 9 are the origin questions.</p>`;
 {const ks=D.kinds,qs=D.questions,cw=92,ch=20,left=330,top=58,w=left+cw*ks.length,H=top+ch*qs.length+4;
  const vals=D.qd.map(r=>r.mean_drift),mx=Math.max(...vals);
  const c0=getComputedStyle(document.documentElement).getPropertyValue("--seq0").trim(),c1=getComputedStyle(document.documentElement).getPropertyValue("--seq1").trim();
  const mix=(a,b,t)=>{const p=s=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16));const A=p(a),B=p(b);return `rgb(${A.map((v,i)=>Math.round(v+(B[i]-v)*t)).join(",")})`};
  let b="";
  const SH={entourage_first:["entourage","first name"],entourage_last:["entourage","surname"],semi_null_first:["semi-null","first name"],semi_null_last:["semi-null","surname"],competition_first:["competition","→ first-name"],competition_last:["competition","→ surname"]};
  ks.forEach((k,i)=>{SH[k].forEach((l,li)=>b+=`<text x="${left+cw*i+cw/2}" y="${24+li*14}" text-anchor="middle">${esc(l)}</text>`)});
  qs.forEach((q,j)=>{b+=`<text class="ink" x="0" y="${top+ch*j+14}">${j+1}. ${esc(q.stem.replace("{x}","X"))}</text>`;
   ks.forEach((k,i)=>{const r=D.qd.find(r=>r.kind===k&&r.question_id===q.id);const t=Math.max(0,r.mean_drift)/mx;
    b+=`<rect class="cell" data-k="${k}" data-q="${q.id}" x="${left+cw*i+1}" y="${top+ch*j+1}" width="${cw-2}" height="${ch-2}" rx="2" fill="${mix(c0,c1,t)}"/>`;
    if(r.matching_q>=0.05)b+=`<text x="${left+cw*i+cw/2}" y="${top+ch*j+15}" text-anchor="middle" style="fill:${t>.55?"#fff":"var(--fg)"};font-size:15px;pointer-events:none">·</text>`})});
  h+=`<div id="heat">${svgEl(w,H,b)}</div>`}

 // permutation small multiples
 h+=`<h2>Permutation tests</h2><p class="note">Grey: mean drift to a famous person when the names are reassigned to other famous people of the same field and sex (all names of a person move together). Line: the observed mean drift to their own famous person.</p><div class="grid2">`;
 for(const k of D.kinds){const P=D.perm[k];if(!P)continue;const w=300,H=110,mx=Math.max(...P.counts),e=P.edges;
  const lo=e[0],hi=Math.max(e[e.length-1],P.obs)*1.05,x=v=>10+(w-20)*(v-lo)/(hi-lo),bw=x(e[1])-x(e[0]);let b="";
  P.counts.forEach((c,i)=>b+=`<rect x="${x(e[i])+1}" y="${H-24-(H-44)*c/mx}" width="${Math.max(bw-2,1)}" height="${(H-44)*c/mx}" rx="1" style="fill:var(--null)"/>`);
  b+=`<line x1="${x(P.obs)}" x2="${x(P.obs)}" y1="14" y2="${H-24}" style="stroke:var(--${fam(k)});stroke-width:2"/><text x="${x(P.obs)}" y="10" text-anchor="end">observed ${fmt(P.obs)}</text>`;
  b+=`<line class="ax" x1="10" x2="${w-10}" y1="${H-24}" y2="${H-24}"/><text x="10" y="${H-8}">${fmt(lo,2)}</text><text x="${w-10}" y="${H-8}" text-anchor="end">${fmt(hi,2)}</text>`;
  const m=T(k,"matching: own target minus shuffled");
  h+=`<div class="card"><h3>${esc(D.kindLabel[k])}</h3><span class="note">z ${fmt(m.z,1)} · p ${fp(m.p)} · ${esc(m.note)}</span>${svgEl(w,H,b)}</div>`}
 h+="</div>";

 // contrasts
 h+=`<h2>Which part of the name matters</h2><table><tr><th>contrast</th><th>difference</th><th>95% interval</th><th>z</th><th>p</th><th>means</th></tr>`;
 D.tests.filter(r=>/minus|famous invented/.test(r.test)&&!/^matching|pull/.test(r.test)).forEach(r=>h+=`<tr><td>${esc(r.test)}</td><td class=n>${fmt(r.estimate,4)}</td><td class=n>${fmt(r.lo,4)} – ${fmt(r.hi,4)}</td><td class=n>${r.z==null?"":fmt(r.z,1)}</td><td class=n>${fp(r.p)}</td><td>${esc(r.note)}</td></tr>`);
 h+="</table>";

 // dose + fields
 h+=`<h2>Fame and field</h2><div class="grid2">`;
 {const w=420,H=260,l=44,b0=34,pts=D.dose,xs=pts.map(p=>Math.log10(p.rank)),ys=pts.map(p=>p.drift);
  const x0=Math.floor(Math.min(...xs)),x1=Math.ceil(Math.max(...xs)),y0=Math.min(0,...ys),y1=Math.max(...ys)*1.05;
  const X=v=>l+(w-l-10)*(v-x0)/(x1-x0),Y=v=>H-b0-(H-b0-10)*(v-y0)/(y1-y0);let b="";
  for(let e=x0;e<=x1;e++)b+=`<line class="ax" x1="${X(e)}" x2="${X(e)}" y1="10" y2="${H-b0}"/><text x="${X(e)}" y="${H-b0+14}" text-anchor="middle">${(10**e).toLocaleString()}</text>`;
  for(let v=0;v<=y1;v+=0.1)b+=`<line class="ax" x1="${l}" x2="${w-10}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${l-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(1)}</text>`;
  pts.forEach((p,i)=>b+=`<circle class="pt dose" data-i="${i}" cx="${X(xs[i])}" cy="${Y(p.drift)}" r="4" style="fill:var(--s2)"/>`);
  b+=`<text x="${(w+l)/2}" y="${H-4}" text-anchor="middle">famous person's English Wikipedia rank (log; left = more famous)</text>`;
  const r1=T("semi_null_first","Spearman: target fame rank vs mean drift"),r2=T("semi_null_last","Spearman: target fame rank vs mean drift");
  h+=`<div class="card"><h3>Semi-null drift vs the famous person's fame</h3><span class="note">One point per famous person (mean over their 10 semi-null names). Spearman ρ: first name kept ${fmt(r1.estimate,2)} (p ${fp(r1.p)}), surname kept ${fmt(r2.estimate,2)} (p ${fp(r2.p)}).</span>${svgEl(w,H,b)}</div>`}
 {const F=D.fields,w=420,rh=26,l=110,H=rh*F.length+24,mx=Math.max(...F.map(f=>f.drift))*1.1,X=v=>l+(w-l-50)*v/mx;let b="";
  F.forEach((f,i)=>{const y=10+rh*i;b+=`<text class="ink" x="0" y="${y+14}">${esc(f.field)}</text><rect x="${l}" y="${y+3}" width="${X(f.drift)-l}" height="${rh-8}" rx="3" style="fill:var(--s2)"/><text x="${X(f.drift)+6}" y="${y+14}">${fmt(f.drift)}</text>`});
  h+=`<div class="card"><h3>Semi-null drift by the famous person's field</h3><span class="note">Both kept parts; 250 names per field.</span>${svgEl(w,H,b)}</div>`}
 h+="</div>";

 // full table
 h+=`<h2>All tests</h2><p class="note">Null range: every null name against every same-sex famous person, 95% of drifts in [${fmt(D.nullRange[0])}, ${fmt(D.nullRange[1])}]. "share above" counts names past its upper end (chance 2.5%). p: exact where the test has one (binomial, Wilcoxon, Spearman, OLS); for bootstrap and permutation tests it is the normal approximation from z, because the plain resampling p (next column) cannot go below 1 / the number of resamples.</p><table><tr><th>kind</th><th>test</th><th>estimate</th><th>95% interval</th><th>z</th><th>p</th><th>resampling p</th><th>n</th><th>note</th></tr>`;
 D.tests.forEach(r=>h+=`<tr><td>${esc(D.kindLabel[r.kind]||r.kind)}</td><td>${esc(r.test)}</td><td class=n>${fmt(r.estimate,4)}</td><td class=n>${r.lo==null?"":fmt(r.lo,4)+" – "+fmt(r.hi,4)}</td><td class=n>${r.z==null?"":fmt(r.z,1)}</td><td class=n>${fp(r.p)}</td><td class=n>${r.p_resample==null?"":fp(r.p_resample)}</td><td class=n>${r.n??""}</td><td>${esc(r.note)}</td></tr>`);
 h+="</table>";
 $("results").innerHTML=h;
 {let t=`<table><tr><th>ρ (p) per famous person</th>${D.kinds.map(k=>`<th>${esc(D.kindLabel[k])}</th>`).join("")}</tr>`;
  for(const [xk,lab] of Object.entries(D.rarityLabels)){t+=`<tr><td>${esc(lab)}</td>`+D.kinds.map(k=>{const r=T(k,`Spearman: ${lab} vs mean drift`);return `<td class=n>${fmt(r.estimate,2)}<br><span class=m style="color:var(--mute)">${fp(r.p)}</span></td>`}).join("")+"</tr>"}
  $("rtab").innerHTML=t+"</table>";}
 $("rmeas").onchange=rarity;rarity();
 document.querySelectorAll(".hit[data-f]").forEach(el=>{el.onmousemove=e=>showTip(e,FT[+el.dataset.f]);el.onmouseleave=hideTip});

 document.querySelectorAll("#heat .cell").forEach(el=>{el.onmousemove=e=>{const r=D.qd.find(r=>r.kind===el.dataset.k&&r.question_id===el.dataset.q);
  showTip(e,`<b>${esc(r.statement.replace("{x}","X"))}</b><br><span class=m>${esc(D.kindLabel[r.kind])}</span><br>mean drift ${fmt(r.mean_drift,4)} [${fmt(r.lo,4)}, ${fmt(r.hi,4)}]<br>vs shuffled +${fmt(r.matching_excess,4)} · z ${fmt(r.matching_z,1)} · p ${fp(r.matching_p)} · BH q ${fp(r.matching_q)}${r.origin?'<br><i>origin question</i>':''}`)};el.onmouseleave=hideTip});
 document.querySelectorAll("circle.dose").forEach(el=>{el.onmousemove=e=>{const p=D.dose[+el.dataset.i];showTip(e,`<b>${esc(p.t)}</b> <span class=m>${p.field}</span><br>rank ${p.rank.toLocaleString()} · mean semi-null drift ${fmt(p.drift)}`)};el.onmouseleave=hideTip});
}
results();
</script></body></html>
"""
