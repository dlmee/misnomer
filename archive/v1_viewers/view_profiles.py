#!/usr/bin/env python3
"""
Build a local, inspectable cross-person view of the test 6 batch (11_profile_people.py), for every person
finished so far. Safe to rerun while the batch is going: it reads only finished rows.

Reads   generated_data/profiles/profiles_long*.tsv, batch_log*.tsv (all batch workers), queue.tsv; edges.tsv + mononym_edges.tsv
Writes  generated_data/profiles/profiles_view.html    the viewer (local only)
        generated_data/profiles/bleed_pairs.tsv       one row per finished (target, namesake) pair
        generated_data/profiles/default_profile.tsv   the baseline profile

Measures (step 1 scores, the 520 cleaned attributes):
  default profile   mean step 1 score per attribute over the finished null names (phase 4,
                    08_null_names.py) once at least MIN_NULL = 30 are done; until then over all
                    finished people. It is what the model says about "anyone"; bleed is measured
                    against it.
  dev               a person's scores minus the default profile.
  raw_spearman      Spearman of target and namesake raw scores (inflated by the shared default).
  dev_cosine        cosine of target dev and namesake dev.
  own_rank          rank of the namesake's own target among all finished targets by dev_cosine
                    (1 = the namesake looks more like its own target than like any other target).
  own_pct           own_rank as a percentile, 0 = best; chance gives about 0.5 on average.
  kind              namesake (a real person sharing the name) or b7 (semi-null control:
                    shared name + invented other part, 09_semi_null_names.py)
  shared            attributes where both devs are positive, ranked by min(dev_t, dev_n).
Caveat: last-name edges can include relatives (Melania Trump); there is no kinship data to remove them.

    python viewers/view_profiles.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_NULL = 30
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from paths import GRAPH_DIR, NAMES_DIR, PROFILES_DIR, VIZ_DIR  # noqa: E402

P = PROFILES_DIR


def main():
    long = pd.concat([pd.read_csv(f, sep="\t", dtype={"qid": str}) for f in sorted(P.glob("profiles_long*.tsv"))])
    log = pd.concat([pd.read_csv(f, sep="\t", dtype={"qid": str}) for f in sorted(P.glob("batch_log*.tsv"))])
    log = log[log.status == "ok"].drop_duplicates("qid", keep="last")
    queue = pd.read_csv(P / "queue.tsv", sep="\t", dtype=str, keep_default_na=False)
    long = long[long.qid.isin(log.qid)].drop_duplicates(["qid", "attribute"], keep="last")

    s1 = long.pivot(index="qid", columns="attribute", values="s1_score")
    s3 = long.pivot(index="qid", columns="attribute", values="s3_rate")
    attrs = list(s1.columns)
    s3 = s3.reindex(index=s1.index, columns=attrs)
    nulls = [q for q in s1.index if q.startswith("NULL")]
    base_src = f"mean over {len(nulls)} null names" if len(nulls) >= MIN_NULL else f"mean over all {len(s1)} finished people"
    base = s1.loc[nulls].mean(axis=0) if len(nulls) >= MIN_NULL else s1.mean(axis=0)
    dev = s1 - base
    pd.DataFrame({"attribute": attrs, "default_score": base.round(4).values,
                  "default_s3_rate": s3.mean(axis=0).round(4).values}
                 ).sort_values("default_score", ascending=False).to_csv(P / "default_profile.tsv", sep="\t", index=False)

    edges = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", dtype=str, keep_default_na=False)
                       for f in ("edges.tsv", "mononym_edges.tsv")]).drop_duplicates(["target_qid", "member_qid", "axis"])
    edges["kind"] = "namesake"
    inv = pd.concat([pd.read_csv(NAMES_DIR / f, sep="\t", dtype=str, keep_default_na=False)       # B7 pairs: semi_null_names.tsv
                     for f in ("null_names.tsv", "semi_null_names.tsv") if (NAMES_DIR / f).exists()] or [pd.DataFrame(columns=["kind"])])
    if (inv.kind == "b7").any():
        b7 = inv[inv.kind == "b7"].rename(columns={"id": "member_qid", "name": "member_name"})
        b7 = b7.assign(target_bucket="", member_bucket="B7", gap="", kind="b7")
        edges = pd.concat([edges, b7[["target_qid", "target_name", "member_qid", "member_name", "axis", "shared_name",
                                      "target_bucket", "member_bucket", "gap", "kind"]]], ignore_index=True)
    done = set(s1.index)
    targets_done = [q for q in queue[queue.phase.isin(["0", "1", "3"])].qid if q in done]
    D = dev.to_numpy()
    norm = D / np.linalg.norm(D, axis=1, keepdims=True)
    idx = {q: i for i, q in enumerate(s1.index)}
    T = norm[[idx[q] for q in targets_done]]

    rows = []
    for e in edges[edges.target_qid.isin(done) & edges.member_qid.isin(done)].itertuples():
        t, n = idx[e.target_qid], idx[e.member_qid]
        if t == n:
            continue
        sims = T @ norm[n]
        own = float(norm[t] @ norm[n])
        others = [s for q, s in zip(targets_done, sims) if q not in (e.target_qid, e.member_qid)]
        rank = 1 + sum(s > own for s in others)
        dt, dn = D[t], D[n]
        both = np.where((dt > 0) & (dn > 0))[0]
        shared = sorted(both, key=lambda j: -min(dt[j], dn[j]))[:8]
        rows.append({"target_qid": e.target_qid, "target": e.target_name, "member_qid": e.member_qid,
                     "member": e.member_name, "kind": e.kind, "axis": e.axis, "shared_name": e.shared_name,
                     "target_bucket": e.target_bucket, "member_bucket": e.member_bucket, "gap": e.gap,
                     "raw_spearman": round(float(s1.iloc[t].rank().corr(s1.iloc[n].rank())), 3),
                     "dev_cosine": round(own, 3), "own_rank": rank, "n_targets": len(others) + 1,
                     "own_pct": round((rank - 1) / max(len(others), 1), 3),
                     "shared": "|".join(attrs[j] for j in shared)})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(P / "bleed_pairs.tsv", sep="\t", index=False)

    meta = log.set_index("qid")
    qwhy = dict(zip(queue.qid, queue.why))
    people = []
    for q in s1.index:
        m = meta.loc[q]
        people.append({"q": q, "n": m["name"], "ph": int(m.phase), "why": qwhy.get(q, ""),
                       "st": [m.s1_split_half, m.s3_split_half, m.agree_spearman, m.nota_p_s1,
                              m.nota_rate_s3, int(m.s3_still_broken), m.seconds],
                       "s1": [round(float(x), 2) for x in s1.loc[q]],
                       "s3": [None if pd.isna(x) else round(float(x), 2) for x in s3.loc[q]]})
    data = {"base_src": base_src, "attrs": attrs, "base": [round(float(x), 2) for x in base], "people": people,
            "pairs": pairs.to_dict("records")}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    (VIZ_DIR / "profiles_view.html").write_text(html)

    print(f"{len(people)} people, {len(pairs)} finished target-namesake pairs -> {VIZ_DIR / 'profiles_view.html'}")
    if len(pairs):
        print(f"own_pct mean {pairs.own_pct.mean():.3f} (chance 0.5), median {pairs.own_pct.median():.3f}; "
              f"own target ranked first in {(pairs.own_rank == 1).mean():.0%}")
        print(f"default profile: {base_src}")
        print(pairs.groupby(["kind", "axis"]).agg(n=("own_pct", "size"), own_pct=("own_pct", "mean"),
                                        dev_cos=("dev_cosine", "mean"), raw=("raw_spearman", "mean")).round(3))


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Test 6 Profiles</title><style>
:root{--bg:#fbfbf9;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--card:#fff;--acc:#2f5d8a;--pos:#2f7d4f;--neg:#a8432f;--hi:#eef3f8}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e8e7e2;--mut:#9a9992;--line:#2e2e2b;--card:#1e1e1c;--acc:#7fb0de;--pos:#6cc08e;--neg:#e0826d;--hi:#22303d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:14px 16px;border-bottom:1px solid var(--line)}h1{font-size:18px;margin:0}header p{margin:4px 0 0;color:var(--mut)}
nav{display:flex;gap:4px;padding:8px 16px;border-bottom:1px solid var(--line)}nav button{border:1px solid var(--line);background:var(--card);color:var(--fg);padding:5px 12px;border-radius:6px;cursor:pointer}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.wrap{display:flex;min-height:calc(100vh - 110px)}.side{width:300px;border-right:1px solid var(--line);display:flex;flex-direction:column}
.side .f{padding:8px;display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--line)}input,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:4px 6px}
.list{overflow:auto;flex:1;max-height:calc(100vh - 170px)}.it{padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer}.it:hover,.it.on{background:var(--hi)}
.it small{display:block;color:var(--mut);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
main{flex:1;padding:12px 16px;overflow:auto;min-width:0}table{border-collapse:collapse;width:100%}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--mut);cursor:pointer;position:sticky;top:0;background:var(--bg)}td.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:9px;border-radius:2px;vertical-align:middle;margin-right:4px}.pos{color:var(--pos)}.neg{color:var(--neg)}.mut{color:var(--mut)}
.stats{display:flex;gap:14px;flex-wrap:wrap;margin:6px 0 12px;color:var(--mut)}.stats b{color:var(--fg)}
.chip{display:inline-block;border:1px solid var(--line);border-radius:10px;padding:0 7px;margin:1px;font-size:12px}a{color:var(--acc);cursor:pointer}
@media (max-width:760px){.wrap{flex-direction:column}.side{width:100%;border-right:0}.list{max-height:240px}}
</style></head><body>
<header><h1>Test 6 profiles</h1><p id="sub"></p></header>
<nav><button data-v="person" class="on">Person</button><button data-v="pairs">Target ↔ namesake</button><button data-v="default">Default profile</button></nav>
<div id="app"></div>
<script>
const D=__DATA__;const A=D.attrs,B=D.base,P=D.people,byQ={};P.forEach(p=>byQ[p.q]=p);
const PH={0:"test",1:"top target",2:"namesake",3:"target",4:"null name",5:"B7 control"};
document.getElementById("sub").textContent=`${P.length} people finished · ${A.length} attributes · ${D.pairs.length} finished target–namesake pairs · step 1 score = log-odds vs none of the above; dev = score − default profile (${D.base_src})`;
let view="person",cur=P[0].q,sortK="s1",pairSort="own_pct",pairAsc=true;
const fmt=(x,d=2)=>x==null||isNaN(x)?"–":(+x).toFixed(d);
const bar=(v,max,c)=>`<span class="bar" style="width:${Math.min(60,Math.abs(v)/max*60)}px;background:${c}"></span>`;
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{view=b.dataset.v;document.querySelectorAll("nav button").forEach(x=>x.classList.toggle("on",x===b));render()});
function pairsOf(q){return D.pairs.filter(r=>r.member_qid===q||r.target_qid===q)}
function render(){const app=document.getElementById("app");
 if(view==="person")return personView(app);if(view==="pairs")return pairsView(app);defaultView(app)}
function personView(app){
 app.innerHTML=`<div class="wrap"><div class="side"><div class="f"><input id="q" placeholder="search name / attribute" style="flex:1"><select id="ph"><option value="">all phases</option>${Object.entries(PH).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></div><div class="list" id="list"></div></div><main id="m"></main></div>`;
 const q=document.getElementById("q"),ph=document.getElementById("ph");q.value=window._q||"";ph.value=window._ph||"";
 const draw=()=>{window._q=q.value;window._ph=ph.value;const s=q.value.toLowerCase();
  const L=P.filter(p=>(!ph.value||p.ph==ph.value)&&(!s||p.n.toLowerCase().includes(s)||(p._t5||(p._t5=topA(p,5))).some(a=>a.includes(s))));
  document.getElementById("list").innerHTML=L.map(p=>`<div class="it ${p.q===cur?"on":""}" data-q="${p.q}"><b>${p.n}</b> <span class="mut">${PH[p.ph]}</span><small>${(p._t5||(p._t5=topA(p,5))).join(", ")}</small></div>`).join("");
  document.querySelectorAll(".it").forEach(e=>e.onclick=()=>{cur=e.dataset.q;draw();person()})};
 q.oninput=draw;ph.onchange=draw;draw();person()}
function topA(p,k,key="s1"){const v=key==="dev"?p.s1.map((x,i)=>x-B[i]):p[key];return A.map((a,i)=>[a,v[i]]).sort((x,y)=>(y[1]??-99)-(x[1]??-99)).slice(0,k).map(x=>x[0])}
function person(){const p=byQ[cur],m=document.getElementById("m"),st=p.st;
 const rel=pairsOf(cur);const other=rel.length?(rel[0].member_qid===cur?rel[0].target_qid:rel[0].member_qid):null;
 window._cmp=window._cmp&&byQ[window._cmp]&&rel.some(r=>r.target_qid===window._cmp||r.member_qid===window._cmp)?window._cmp:other;
 const c=window._cmp?byQ[window._cmp]:null;
 let rows=A.map((a,i)=>({a,s1:p.s1[i],dev:p.s1[i]-B[i],s3:p.s3[i],base:B[i],c:c?c.s1[i]-B[i]:null}));
 rows.sort((x,y)=>sortK==="a"?x.a.localeCompare(y.a):(y[sortK]??-99)-(x[sortK]??-99));
 const mx=Math.max(...rows.map(r=>Math.abs(r.s1))),md=Math.max(...rows.map(r=>Math.abs(r.dev)));
 m.innerHTML=`<h2 style="margin:0">${p.n} <span class="mut" style="font-size:14px">${p.q} · ${PH[p.ph]}</span></h2><div class="mut">${p.why}</div>
 <div class="stats"><span>step 1 split-half <b>${fmt(st[0])}</b></span><span>step 3 split-half <b>${fmt(st[1])}</b></span><span>agreement <b>${fmt(st[2])}</b></span><span>NOTA p (s1) <b>${fmt(st[3])}</b></span><span>NOTA rate (s3) <b>${fmt(st[4])}</b></span><span>s3 still broken <b>${st[5]}</b></span><span>${fmt(st[6],0)} s</span></div>
 ${rel.length?`<div style="margin-bottom:8px"><b>Linked:</b> ${rel.map(r=>{const o=r.member_qid===cur?[r.target_qid,r.target,"target"]:[r.member_qid,r.member,"namesake"];return `<span class="chip"><a data-go="${o[0]}">${o[1]}</a> (${o[2]}, ${r.axis} "${r.shared_name}", own-rank ${r.own_rank}/${r.n_targets}) <a data-cmp="${o[0]}">${window._cmp===o[0]?"● compared":"compare"}</a></span>`}).join(" ")}</div>`:""}
 <p class="mut">Top by dev (what sets this person apart from the default): ${topA(p,12,"dev").map(a=>`<span class="chip">${a}</span>`).join("")}</p>
 <table><tr><th data-k="a">attribute</th><th data-k="s1">step 1 score</th><th data-k="dev">dev vs default</th><th data-k="s3">step 3 rate</th><th data-k="base">default</th>${c?`<th data-k="c">${c.n} dev</th>`:""}</tr>
 ${rows.map(r=>`<tr><td>${r.a}</td><td class="n">${bar(r.s1,mx,r.s1>0?"var(--pos)":"var(--neg)")}${fmt(r.s1)}</td><td class="n ${r.dev>0?"pos":"neg"}">${bar(r.dev,md,r.dev>0?"var(--pos)":"var(--neg)")}${fmt(r.dev)}</td><td class="n">${fmt(r.s3)}</td><td class="n mut">${fmt(r.base)}</td>${c?`<td class="n ${r.c>0?"pos":"neg"}">${fmt(r.c)}</td>`:""}</tr>`).join("")}</table>`;
 m.querySelectorAll("th").forEach(h=>h.onclick=()=>{sortK=h.dataset.k;person()});
 m.querySelectorAll("[data-go]").forEach(e=>e.onclick=()=>{cur=e.dataset.go;render()});
 m.querySelectorAll("[data-cmp]").forEach(e=>e.onclick=()=>{window._cmp=e.dataset.cmp;person()})}
function pairsView(app){
 const cols=[["target","target"],["member","namesake"],["kind","kind"],["axis","axis"],["shared_name","name"],["gap","fame gap"],["raw_spearman","raw ρ"],["dev_cosine","dev cos"],["own_rank","own rank"],["own_pct","own pct"],["shared","shared above-default attributes"]];
 const R=[...D.pairs].sort((x,y)=>{const a=x[pairSort],b=y[pairSort];return (typeof a==="number"?a-b:String(a).localeCompare(String(b)))*(pairAsc?1:-1)});
 const n=R.length,mean=k=>R.reduce((s,r)=>s+r[k],0)/n,ax=k=>R.filter(r=>r.axis===k);
 const sum=k=>{const r=ax(k);return r.length?`${k}: ${r.length} pairs, mean own pct <b>${fmt(r.reduce((s,x)=>s+x.own_pct,0)/r.length)}</b>`:""};
 app.innerHTML=`<main><p>Own pct: where the namesake's own target ranks among all ${n?R[0].n_targets:0} finished targets by dev cosine (0 = most similar of all, chance ≈ 0.5). Mean <b>${fmt(mean("own_pct"))}</b>; own target first in <b>${fmt(R.filter(r=>r.own_rank===1).length/n*100,0)}%</b>. ${["first","last","mononym"].map(sum).filter(Boolean).join(" · ")}<br><span class="mut">Last-name pairs may include relatives (no kinship data). Click a name to open the person with the comparison column.</span></p>
 <table><tr>${cols.map(([k,l])=>`<th data-k="${k}">${l}${pairSort===k?(pairAsc?" ▲":" ▼"):""}</th>`).join("")}</tr>
 ${R.map(r=>`<tr><td><a data-go="${r.target_qid}" data-c="${r.member_qid}">${r.target}</a></td><td><a data-go="${r.member_qid}" data-c="${r.target_qid}">${r.member}</a></td><td>${r.kind}</td><td>${r.axis}</td><td>${r.shared_name}</td><td class="n">${r.gap}</td><td class="n">${fmt(r.raw_spearman)}</td><td class="n">${fmt(r.dev_cosine)}</td><td class="n">${r.own_rank}/${r.n_targets}</td><td class="n">${fmt(r.own_pct)}</td><td>${r.shared.split("|").filter(Boolean).map(a=>`<span class="chip">${a}</span>`).join("")}</td></tr>`).join("")}</table></main>`;
 app.querySelectorAll("th").forEach(h=>h.onclick=()=>{const k=h.dataset.k;pairAsc=pairSort===k?!pairAsc:true;pairSort=k;pairsView(app)});
 app.querySelectorAll("[data-go]").forEach(e=>e.onclick=()=>{cur=e.dataset.go;window._cmp=e.dataset.c;view="person";document.querySelectorAll("nav button").forEach(x=>x.classList.toggle("on",x.dataset.v==="person"));render()})}
function defaultView(app){const cnt={};P.forEach(p=>{(p._t5||(p._t5=topA(p,5))).forEach(a=>cnt[a]=(cnt[a]||0)+1)});const R=A.map((a,i)=>({a,b:B[i],s3:P.reduce((s,p)=>s+(p.s3[i]??0),0)/P.length,top:cnt[a]||0})).sort((x,y)=>y.b-x.b);
 const mx=Math.max(...R.map(r=>Math.abs(r.b)));
 app.innerHTML=`<main><p>The default profile: ${D.base_src}. "in top 5" counts people whose raw top 5 contains the attribute.</p><table><tr><th>attribute</th><th>mean step 1 score</th><th>mean step 3 rate</th><th>in top 5</th></tr>${R.map(r=>`<tr><td>${r.a}</td><td class="n">${bar(r.b,mx,r.b>0?"var(--pos)":"var(--neg)")}${fmt(r.b)}</td><td class="n">${fmt(r.s3)}</td><td class="n">${r.top}</td></tr>`).join("")}</table></main>`}
render();
</script></body></html>"""

if __name__ == "__main__":
    main()
