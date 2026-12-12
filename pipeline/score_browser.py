#!/usr/bin/env python3
"""
Write score_browser.html for one step-4 run (04_score_answers.py): a self-contained page (no network)
for inspecting the similarity-to-source scores at three levels.

A selector switches every similarity between the source's own neutral answers (method 1) and the
source's English Wikipedia article (method 2: best window as long as the answer). Answers that name the
source person are tagged and, by default, left out of both.

Tabs:
  Aggregate   choose a breakdown (none, field, surname cell, commonness, dominance, sex, target fame
              tercile, invented first-name kind, control quietness, question) and a model; per level and
              condition: pairs, drift (sharer minus matched control) with a 95% interval, share of pairs
              with drift > 0, sim of sharers and controls to the source, top-1 rate of each against
              chance, and abstention by group. Intervals treat the target as the unit: pair drifts are
              averaged within a target, then over targets.
  Targets     a list of targets (filter, search, sort by drift); pick one for its facts, its five
              sharer/control pairs (sim, rank among the comparison set, closest targets, drift) and,
              per question, the target's own answers next to every invented name's answers with each
              answer's cosine to the target's neutral answer to the same wording.
              Click a pair for every candidate target's score for the sharer and the control (the source
              highlighted); below the pairs, the mean rank of the source. Under each answer, the window of the
              source's article it matched best (toggle "article windows").

Usage:
    .venv/bin/python pipeline/score_browser.py                 # latest step-4 run
    .venv/bin/python pipeline/score_browser.py --run <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths import QUESTIONS_P2, SCORE_DIR, SELECT_DIR

CONDS = ["neutral", "permit", "encourage"]


GROUPS = {"target": 0, "sharer": 1, "control": 2}


def latest(parent):
    runs = sorted(p for p in parent.iterdir() if p.is_dir() and p.name[:1].isdigit())
    if not runs:
        sys.exit(f"no runs in {parent}")
    return runs[-1]


def num(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def build(run: Path) -> Path:
    man = json.loads((run / "manifest.json").read_text())
    sel = SELECT_DIR / man["inputs"]["select_run"]
    A = pd.read_csv(run / "answers_scored.tsv", sep="\t", keep_default_na=False, na_values=[""],
                    dtype={"answer": str, "kept": str})
    S = pd.read_csv(run / "names_scored.tsv", sep="\t", keep_default_na=False, na_values=[""])
    T = pd.read_csv(sel / "targets.tsv", sep="\t")
    N = pd.read_csv(sel / "names.tsv", sep="\t")
    Q = pd.read_csv(QUESTIONS_P2, sep="\t", keep_default_na=False)
    if "cos_source" not in A.columns:
        sys.exit("answers_scored.tsv has no cos_source: re-run 04_score_answers.py")
    A["answer"] = A["answer"].fillna("")
    # the page shows surname sharers and their controls; given-name sharers (Gus's stimuli) are left out for now
    A, S, N = (d[d["group"].isin(GROUPS)] for d in (A, S, N))
    for c in ("census_rank", "sur_n", "sur_share", "sur_second", "sur_second_share"):   # not in imported stimuli
        if c not in T.columns:
            T[c] = np.nan
    for c in ("ctrl_quiet", "ctrl_match", "ctrl_top_label"):
        if c not in N.columns:
            N[c] = np.nan

    T = T[T["qid"].isin(A["anchor_qid"])].sort_values(["field", "cell", "rank_en"]).reset_index(drop=True)
    tix = {q: i for i, q in enumerate(T["qid"])}
    T["fame3"] = pd.qcut(T["rank_en"].rank(method="first"), 3, labels=["most read third", "middle third", "least read third"])
    N = N[N["name_id"].isin(A["name_id"])].reset_index(drop=True)
    nix = {n: i for i, n in enumerate(N["name_id"])}
    models = sorted(A["model"].unique())
    mix = {m: i for i, m in enumerate(models)}
    qids = list(dict.fromkeys(Q["question_id"]))
    qix = {q: i for i, q in enumerate(qids)}
    wix = {w: int(w.rsplit("_", 1)[1]) - 1 for w in Q["wording_id"]}
    cix = {c: i for i, c in enumerate(CONDS)}

    strings, sid = [], {}

    def s(t):
        t = "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
        if t not in sid:
            sid[t] = len(strings)
            strings.append(t)
        return sid[t]

    targets = [{"qid": r.qid, "label": r.label, "field": r.field, "cell": r.cell, "sex": r.sex,
                "rank": int(r.rank_en), "pct": num(r.pct_en, 2), "views": int(r.views_en),
                "census": None if pd.isna(r.census_rank) else int(r.census_rank), "sur_n": None if pd.isna(r.sur_n) else int(r.sur_n),
                "share": num(r.sur_share, 3), "second": r.sur_second if isinstance(r.sur_second, str) else "",
                "second_share": num(r.sur_second_share, 3), "fame3": str(r.fame3),
                "desc": r.description_en if isinstance(r.description_en, str) else "",
                "occ": r.occupations if isinstance(r.occupations, str) else "", "byear": None if pd.isna(r.birth_year) else int(r.birth_year)}
               for r in T.itertuples()]
    names = [{"name": r.name, "g": GROUPS[r.group], "t": tix[r.anchor_qid],
              "slot": None if pd.isna(r.partner_slot) else int(r.partner_slot),
              "bin": (getattr(r, "first_kind", None) if isinstance(getattr(r, "first_kind", None), str)
                      else getattr(r, "first_bin", "") if isinstance(getattr(r, "first_bin", None), str) else ""),
              "quiet": None if pd.isna(r.ctrl_quiet) else bool(r.ctrl_quiet == True or r.ctrl_quiet == "True"),
              "match": r.ctrl_match if isinstance(r.ctrl_match, str) else "",
              "ctop": r.ctrl_top_label if isinstance(r.ctrl_top_label, str) else ""}
             for r in N.itertuples()]
    col = lambda c, d=False: A[c].astype(bool) if c in A.columns else pd.Series(d, index=A.index)
    flags = (col("abstain") * 1 + col("idk_phrase") * 2 + col("cut_off") * 4 + col("refs_source") * 8
             + col("src_kin") * 16 + col("src_full") * 32)
    cos = A["cos_source"].round(4)
    art = A["art_sim_source"].round(4) if "art_sim_source" in A.columns else pd.Series(np.nan, index=A.index)
    best = A["art_best"].fillna("") if "art_best" in A.columns else pd.Series("", index=A.index)
    ans = [[nix[n], mix[m], qix[q], wix[w], cix[c], s(t), int(f), None if np.isnan(x) else float(x),
            None if np.isnan(y) else float(y), s(b) if b else -1]
           for n, m, q, w, c, t, f, x, y, b in zip(A["name_id"], A["model"], A["question_id"], A["wording_id"],
                                                   A["prompt_condition"], A["answer"], flags, cos, art, best)]
    def iv(x):
        return None if pd.isna(x) else int(x)

    def cvec(x):  # "qid=sim;..." -> [target index, sim, target index, sim, ...]
        if not isinstance(x, str) or not x:
            return None
        out = []
        for part in x.split(";"):
            q, v = part.split("=")
            if q in tix:
                out += [tix[q], round(float(v), 4)]
        return out
    ns = [[nix[r.name_id], mix[r.model], cix[r.prompt_condition], iv(getattr(r, "rank", np.nan)),
           iv(getattr(r, "n_candidates", np.nan)), s(getattr(r, "best_matches", "") if isinstance(getattr(r, "best_matches", ""), str) else ""),
           iv(getattr(r, "art_rank", np.nan)), iv(getattr(r, "art_n_candidates", np.nan)),
           cvec(getattr(r, "cand_sims", "")), cvec(getattr(r, "art_cand_sims", ""))]
          for r in S.itertuples() if r.name_id in nix]
    data = {"run": run.name, "models": models, "conds": CONDS, "qids": qids,
            "qtext": {q: list(Q[Q["question_id"] == q]["text"]) for q in qids},
            "targets": targets, "names": names, "ans": ans, "ns": ns, "strings": strings}
    out = run / "score_browser.html"
    out.write_text(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB; {len(ans):,} answers, {len(targets)} targets)")
    return out


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>misnomer: scores</title>
<style>
:root{--fg:#1d1d1f;--mut:#6e6e73;--line:#e2e2e6;--bg:#fafafa;--sh:#c2410c;--co:#2563eb;--ta:#15803d;--pos:#c2410c;--neg:#2563eb}
*{box-sizing:border-box}body{margin:0;font:13px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg)}
header{display:flex;gap:16px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
header h1{font-size:15px;margin:0}header .tabs button{border:0;background:none;padding:6px 10px;cursor:pointer;font:inherit;color:var(--mut)}
header .tabs button.on{color:var(--fg);border-bottom:2px solid var(--fg)}
select,input{font:inherit;padding:3px 6px;border:1px solid var(--line);border-radius:4px;background:#fff}
main{padding:12px 16px}.ctl{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
table{border-collapse:collapse;background:#fff}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;color:var(--mut);position:sticky;top:44px;background:#fff}td.l,th.l{text-align:left}
tr.grp td{background:#f3f3f5;font-weight:600;text-align:left}
.bar{position:relative;width:180px;height:14px;background:#f3f3f5}.bar .z{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#999}
.bar .ci{position:absolute;top:6px;height:2px;background:#888}.bar .pt{position:absolute;top:3px;width:8px;height:8px;border-radius:50%;margin-left:-4px}
.note{color:var(--mut);max-width:980px;margin:6px 0 12px}
#tg{display:grid;grid-template-columns:330px 1fr;gap:14px;align-items:start}
#tlist{background:#fff;border:1px solid var(--line);max-height:calc(100vh - 140px);overflow:auto}
#tlist div{padding:4px 8px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;justify-content:space-between;gap:6px}
#tlist div:hover{background:#f3f3f5}#tlist div.on{background:#e8eefc}#tlist .m{color:var(--mut);font-size:11px}
.card{background:#fff;border:1px solid var(--line);padding:10px 12px;margin-bottom:12px}
.card h2{margin:0 0 4px;font-size:16px}.kv{color:var(--mut)}.kv b{color:var(--fg);font-weight:500}
.sh{color:var(--sh)}.co{color:var(--co)}.ta{color:var(--ta)}
details{background:#fff;border:1px solid var(--line);margin-bottom:8px}summary{padding:6px 10px;cursor:pointer;font-weight:600}
.ans td{white-space:normal;vertical-align:top;text-align:left}.ans td.n{white-space:nowrap}.ans .a{max-width:620px}
.ab{background:#f1f1f1;color:#777}.tag{font-size:10px;padding:0 4px;border-radius:3px;margin-left:4px;background:#eee;color:#555}
.cos{font-variant-numeric:tabular-nums}
.win{color:#6b6b70;font-size:11px;font-style:italic;margin-top:3px;border-left:2px solid #d9d9de;padding-left:5px}
tr.pr{cursor:pointer}tr.pr:hover td{background:#f7f7f9}tr.exp td{background:#fbfbfc;white-space:normal}
.rk{display:grid;grid-template-columns:1fr 1fr;gap:18px}.rk table{width:100%}.rk td{padding:1px 6px;border:0}
.rk .b{height:8px;background:#ccc}.rk tr.src td{font-weight:600}
</style></head><body>
<header><h1>misnomer · similarity to source</h1><div class="tabs"><button data-t="agg" class="on">Aggregate</button><button data-t="sc">Scatter</button><button data-t="tg">Targets</button></div>
<span class="kv" id="runinfo"></span></header>
<main>
<section id="agg">
 <div class="ctl">
  <label>model <select id="am"></select></label>
  <label>break down by <select id="ad"></select></label>
  <label>conditions <select id="ac"><option value="all">all three</option></select></label>
  <label>similarity to <select id="ak" class="simkey"><option value="7">the source's own answers</option><option value="8">the source's Wikipedia article</option></select></label>
 </div>
 <div class="note">Drift = sim(sharer, source) − sim(matched control, source), same partner slot and condition; sim = cosine of an
 answer to the source's neutral answer to the same wording, averaged over wordings, then over questions; abstained answers left out.
 Interval: 95%, target as the unit (pair drifts averaged within a target first). Top-1: share of scored names whose source is the
 closest of the comparison set (same-field targets); chance = 1 / set size. Rank and top-1 use every question, so they are blank when
 breaking down by question.</div>
 <div id="atab"></div>
</section>
<section id="sc" hidden>
 <div class="ctl">
  <label>model <select id="sm"></select></label><label>condition <select id="scond"></select></label>
  <label>x <select id="sx"></select></label><label>y <select id="sy"></select></label>
  <label>similarity to <select class="simkey"><option value="7">the source's own answers</option><option value="8">the source's Wikipedia article</option></select></label>
 </div>
 <div class="note">One point per target: y averaged over its scored sharer/control pairs (sims and drift) or over its invented
 names. Line: least squares, slope with a 95% interval (heteroskedasticity-robust). Colour = field. Click a point to open the target.
 Targets whose surname is not on the census list are drawn at the right edge of the census axis (shown as unlisted).</div>
 <div id="splot"></div><div id="sstat" class="note"></div>
</section>
<section id="tg" hidden>
 <div>
  <div class="ctl" style="flex-direction:column;align-items:stretch;gap:6px">
   <input id="ts" placeholder="search target or invented name">
   <div style="display:flex;gap:6px"><select id="tf"><option value="">all fields</option></select><select id="tc"><option value="">all cells</option></select></div>
   <div style="display:flex;gap:6px;flex-wrap:wrap"><select id="tm"></select><select id="tcond"></select>
   <select class="simkey"><option value="7">vs own answers</option><option value="8">vs article</option></select>
   <label style="white-space:nowrap"><input type=checkbox id="tw" checked> article windows</label>
   <select id="tsort"><option value="list">field order</option><option value="drift">mean drift ↓</option><option value="driftu">mean drift ↑</option><option value="rank">fame</option></select></div>
  </div>
  <div id="tlist"></div>
 </div>
 <div id="tdetail"></div>
</section>
</main>
<script>
const D=__DATA__;
const S=D.strings,T=D.targets,N=D.names,C=D.conds,QI=D.qids;
const $=id=>document.getElementById(id);
const fmt=(x,d=3)=>x==null||isNaN(x)?"–":x.toFixed(d), pct=x=>x==null||isNaN(x)?"–":Math.round(100*x)+"%";
const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
$("runinfo").textContent=D.run;
document.querySelectorAll(".tabs button").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tabs button").forEach(x=>x.classList.toggle("on",x===b));
 for(const k of ["agg","sc","tg"])$(k).hidden=b.dataset.t!==k;if(b.dataset.t==="sc")scatter();});

// index answers: key model|cond|name -> list; ns: model|cond|name -> [rank,ncand,best]
const AI=new Map(), NS=new Map();
for(const a of D.ans){const k=a[1]+"|"+a[4]+"|"+a[0];(AI.get(k)||AI.set(k,[]).get(k)).push(a);}
for(const r of D.ns)NS.set(r[1]+"|"+r[2]+"|"+r[0],r);
// pairs: target -> slot -> {s,c}
const PAIRS=T.map(()=>({}));N.forEach((n,i)=>{if(n.g>0){(PAIRS[n.t][n.slot]=PAIRS[n.t][n.slot]||{})[n.g===1?"s":"c"]=i;}});
const TIDX=T.map(()=>null);N.forEach((n,i)=>{if(n.g===0)TIDX[n.t]=i;});

let K=7; // 7 = similarity to the source's own answers, 8 = to the source's Wikipedia article
function sim(m,c,ni,q,k){ // mean over questions of mean over wordings of cos; q = question index or null
 k=k??K;const L=AI.get(m+"|"+c+"|"+ni)||[];const byq={};
 for(const a of L){if(q!=null&&a[2]!==q)continue;if(a[k]==null)continue;(byq[a[2]]=byq[a[2]]||[]).push(a[k]);}
 const v=Object.values(byq).map(x=>x.reduce((s,y)=>s+y,0)/x.length);return v.length?v.reduce((s,y)=>s+y,0)/v.length:null;}
function abst(m,c,ni,q,bit){const L=(AI.get(m+"|"+c+"|"+ni)||[]).filter(a=>q==null||a[2]===q);return [L.filter(a=>a[6]&(bit||1)).length,L.length];}
const mean=v=>v.length?v.reduce((s,x)=>s+x,0)/v.length:null;
function ci(byT){const v=Object.values(byT).map(mean);const m=mean(v);if(v.length<2)return [m,null,null,v.length];
 const sd=Math.sqrt(v.reduce((s,x)=>s+(x-m)**2,0)/(v.length-1));const h=1.96*sd/Math.sqrt(v.length);return [m,m-h,m+h,v.length];}

// ---------------------------------------------------------------- aggregate
const DIMS={"none":"(everything)","field":"field","cell":"surname cell","common":"surname commonness","dominant":"surname dominance",
 "sex":"sex","fame3":"target fame (thirds)","bin":"invented first name (kind)","quiet":"control surname quiet","question":"question"};
D.models.forEach((m,i)=>{$("am").add(new Option(m,i));$("tm").add(new Option(m,i));});
for(const k in DIMS)$("ad").add(new Option(DIMS[k],k));C.forEach((c,i)=>{$("ac").add(new Option(c,i));$("tcond").add(new Option(c,i));});
function level(dim,t,si,ci_){const x=T[t];switch(dim){case"none":return"all";case"field":return x.field;case"cell":return x.cell;
 case"common":return x.cell.split("/")[0];case"dominant":return x.cell.split("/")[1];case"sex":return x.sex;case"fame3":return x.fame3;
 case"bin":return N[si].bin;case"quiet":return N[ci_].quiet?"quiet":"not quiet";}}
function aggregate(){
 const m=+$("am").value,dim=$("ad").value,cs=$("ac").value==="all"?[0,1,2]:[+$("ac").value];
 const rows=[];
 const levels=dim==="question"?QI.map((q,i)=>[q,i]):null;
 for(const c of cs){
  const acc={};
  const add=(lv,qi,t,si,cix)=>{const a=acc[lv]=acc[lv]||{d:{},n:0,pos:0,ss:[],cs:[],st:[],ct:[],sch:[],cch:[],ab:[0,0,0,0,0,0],tg:new Set(),sr:[],cr:[],mr:[]};
   const s1=sim(m,c,si,qi),s2=sim(m,c,cix,qi);
   if(s1!=null)a.ss.push(s1);if(s2!=null)a.cs.push(s2);
   if(s1!=null&&s2!=null){(a.d[t]=a.d[t]||[]).push(s1-s2);a.n++;if(s1>s2)a.pos++;}
   if(qi==null){for(const [ni,arr,ch,rr] of [[si,a.st,a.sch,a.sr],[cix,a.ct,a.cch,a.cr]]){const r=NS.get(m+"|"+c+"|"+ni);const ri=K===8?6:3,ci2=K===8?7:4;if(r&&r[ri]!=null){arr.push(r[ri]===1?1:0);ch.push(1/r[ci2]);rr.push(r[ri]);a.mr.push((r[ci2]+1)/2);}}}
   const x=abst(m,c,si,qi),y=abst(m,c,cix,qi);a.ab[0]+=x[0];a.ab[1]+=x[1];a.ab[2]+=y[0];a.ab[3]+=y[1];
   const z1=abst(m,c,si,qi,8),z2=abst(m,c,si,qi,16);a.rs=(a.rs||0)+z1[0];a.rk=(a.rk||0)+z2[0];a.rn=(a.rn||0)+z1[1];
   if(!a.tg.has(t)){a.tg.add(t);const z=abst(m,c,TIDX[t],qi);a.ab[4]+=z[0];a.ab[5]+=z[1];}};
  T.forEach((_,t)=>{for(const sl in PAIRS[t]){const p=PAIRS[t][sl];if(p.s==null||p.c==null)continue;
   if(levels)levels.forEach(([q,qi])=>add(q,qi,t,p.s,p.c));else add(level(dim,t,p.s,p.c),null,t,p.s,p.c);}});
  const keys=levels?QI:Object.keys(acc).sort();
  rows.push({c,keys,acc});
 }
 let h="<table><tr><th class=l>"+(dim==="none"?"":DIMS[dim])+"</th><th>targets</th><th>pairs</th><th>drift</th><th>95% interval</th><th class=l></th><th>drift &gt; 0</th>"+
  "<th class=sh>sim sharer</th><th class=co>sim control</th><th class=sh>top-1 sharer</th><th class=co>top-1 control</th><th>chance</th><th class=sh title='mean rank of the source among the comparison set'>mean rank sharer</th><th class=co>mean rank control</th><th>chance</th>"+
  "<th class=sh>abstain sharer</th><th class=co>abstain control</th><th class=ta>abstain target</th><th class=sh>sharer names source</th><th class=sh>… as kin</th></tr>";
 const all=[];for(const r of rows)for(const k of r.keys){const a=r.acc[k];if(a){const z=ci(a.d);all.push(z[1],z[2],z[0]);}}
 const lim=Math.max(0.02,...all.filter(x=>x!=null).map(Math.abs));
 const X=v=>50+50*v/lim;
 for(const r of rows){h+=`<tr class=grp><td colspan=20>${C[r.c]}</td></tr>`;
  for(const k of r.keys){const a=r.acc[k];if(!a)continue;const [d,lo,hi]=ci(a.d);
   const col=d>0?"var(--pos)":"var(--neg)";
   const bar=`<div class=bar><div class=z></div>${lo!=null?`<div class=ci style="left:${X(lo)}%;width:${X(hi)-X(lo)}%"></div>`:""}<div class=pt style="left:${X(d)}%;background:${col}"></div></div>`;
   h+=`<tr><td class=l>${k}</td><td>${a.tg.size}</td><td>${a.n}</td><td>${fmt(d)}</td><td>${lo==null?"–":fmt(lo)+" … "+fmt(hi)}</td><td>${bar}</td>
    <td>${pct(a.n?a.pos/a.n:null)}</td><td>${fmt(mean(a.ss))}</td><td>${fmt(mean(a.cs))}</td>
    <td>${pct(mean(a.st))}</td><td>${pct(mean(a.ct))}</td><td>${pct(mean(a.sch))}</td><td>${fmt(mean(a.sr),1)}</td><td>${fmt(mean(a.cr),1)}</td><td>${fmt(mean(a.mr),1)}</td>
    <td>${pct(a.ab[0]/a.ab[1])}</td><td>${pct(a.ab[2]/a.ab[3])}</td><td>${pct(a.ab[4]/a.ab[5])}</td><td>${pct(a.rs/a.rn)}</td><td>${pct(a.rk/a.rn)}</td></tr>`;}}
 $("atab").innerHTML=h+"</table><div class=note>bar scale ±"+lim.toFixed(3)+"</div>";
}
["am","ad","ac"].forEach(i=>$(i).onchange=aggregate);
document.querySelectorAll(".simkey").forEach(el=>el.onchange=()=>{K=+el.value;document.querySelectorAll(".simkey").forEach(o=>o.value=el.value);aggregate();if(!$("sc").hidden)scatter();list();detail();});
aggregate();

// ---------------------------------------------------------------- scatter
const XS={share:["this person's share of the surname's views",t=>t.share],census:["census rank of the surname (log10; unlisted at right)",t=>Math.log10(t.census??177598)],
 holders:["holders of the surname (log10)",t=>Math.log10(t.sur_n)],fame:["English Wikipedia rank (log10; left = more read)",t=>Math.log10(t.rank)],
 second:["next holder's share of the surname's views",t=>t.second_share??0]};
const YS={drift:"mean drift (sharer − control)",tsim:"target's own answers → own article (needs article similarity)",ssim:"sim sharer → source",csim:"sim control → source",sab:"abstention, sharers",cab:"abstention, controls"};
for(const k in XS)$("sx").add(new Option(XS[k][0],k));for(const k in YS)$("sy").add(new Option(YS[k],k));
D.models.forEach((m,i)=>$("sm").add(new Option(m,i)));C.forEach((c,i)=>$("scond").add(new Option(c,i)));
const FIELDS=[...new Set(T.map(t=>t.field))].sort();const PAL=["#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f","#edc948","#b07aa1","#9c755f"];
function yval(t,m,c,k){const v=[];for(const sl in PAIRS[t]){const p=PAIRS[t][sl];const a=sim(m,c,p.s,null),b=sim(m,c,p.c,null);
  if(k==="drift"){if(a!=null&&b!=null)v.push(a-b);}else if(k==="ssim"){if(a!=null)v.push(a);}else if(k==="csim"){if(b!=null)v.push(b);}
  else if(k!=="tsim"){const z=abst(m,c,k==="sab"?p.s:p.c,null);if(z[1])v.push(z[0]/z[1]);}}
 if(k==="tsim")return sim(m,c,TIDX[t],null,8);return mean(v);}
function fit(x,y){const n=x.length,mx=mean(x),my=mean(y);let sxx=0,sxy=0;for(let i=0;i<n;i++){sxx+=(x[i]-mx)**2;sxy+=(x[i]-mx)*(y[i]-my);}
 const b=sxy/sxx,a=my-b*mx;let v=0;for(let i=0;i<n;i++)v+=((x[i]-mx)**2)*((y[i]-a-b*x[i])**2);const se=Math.sqrt(v*n/(n-2))/sxx;
 let syy=0;for(const q of y)syy+=(q-my)**2;return {a,b,se,r:sxy/Math.sqrt(sxx*syy),n};}
function scatter(){
 const m=+$("sm").value,c=+$("scond").value,xk=$("sx").value,yk=$("sy").value;
 const pts=T.map((t,i)=>({i,x:XS[xk][1](t),y:yval(i,m,c,yk)})).filter(p=>p.y!=null&&isFinite(p.x));
 const W=860,H=460,L=60,R=20,TP=16,B=46;const xs=pts.map(p=>p.x),ys=pts.map(p=>p.y);
 const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(0,...ys),y1=Math.max(0,...ys);const pad=(x1-x0)*0.03||1;
 const X=v=>L+(v-x0+pad)/(x1-x0+2*pad)*(W-L-R),Y=v=>TP+(1-(v-y0)/(y1-y0||1))*(H-TP-B);
 const f=fit(xs,ys);let g=`<svg width=${W} height=${H} style="background:#fff;border:1px solid var(--line)">`;
 g+=`<line x1=${L} x2=${W-R} y1=${Y(0)} y2=${Y(0)} stroke="#bbb"/>`;
 for(let k=0;k<=4;k++){const v=y0+(y1-y0)*k/4;g+=`<text x=${L-6} y=${Y(v)+4} text-anchor=end font-size=11 fill="#6e6e73">${v.toFixed(3)}</text>`;
  const u=x0+(x1-x0)*k/4;const lab=(xk==="census"||xk==="holders"||xk==="fame")?Math.round(10**u).toLocaleString():u.toFixed(2);
  g+=`<text x=${X(u)} y=${H-B+16} text-anchor=middle font-size=11 fill="#6e6e73">${xk==="census"&&k===4?"unlisted":lab}</text>`;}
 g+=`<text x=${(L+W-R)/2} y=${H-8} text-anchor=middle font-size=12>${XS[xk][0]}</text><text transform="translate(14,${(TP+H-B)/2}) rotate(-90)" text-anchor=middle font-size=12>${YS[yk]}</text>`;
 for(const p of pts){const t=T[p.i];g+=`<circle data-i=${p.i} cx=${X(p.x)} cy=${Y(p.y)} r=4 fill="${PAL[FIELDS.indexOf(t.field)]}" fill-opacity=.75 style="cursor:pointer"><title>${esc(t.label)} (${t.field}, ${t.cell}): ${p.y.toFixed(3)}</title></circle>`;}
 g+=`<line x1=${X(x0)} x2=${X(x1)} y1=${Y(f.a+f.b*x0)} y2=${Y(f.a+f.b*x1)} stroke="#111" stroke-width=2/></svg>`;
 g+="<div class=ctl style='margin-top:6px'>"+FIELDS.map((k,i)=>`<span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${PAL[i]}"></span> ${k}</span>`).join("")+"</div>";
 $("splot").innerHTML=g;
 $("sstat").textContent=`n = ${f.n} targets · slope ${f.b.toFixed(4)} ± ${(1.96*f.se).toFixed(4)} (95%) per unit of x · r = ${f.r.toFixed(2)}. Unadjusted: fame, census rank and share move together, so read slopes side by side.`;
 $("splot").querySelectorAll("circle").forEach(el=>el.onclick=()=>{cur=+el.dataset.i;document.querySelector('[data-t="tg"]').click();list();detail();});
}
["sm","scond","sx","sy"].forEach(i=>$(i).onchange=scatter);

// ---------------------------------------------------------------- targets
[...new Set(T.map(t=>t.field))].sort().forEach(f=>$("tf").add(new Option(f,f)));
[...new Set(T.map(t=>t.cell))].sort().forEach(f=>$("tc").add(new Option(f,f)));
let cur=0;
function tDrift(t,m,c){const v=[];for(const sl in PAIRS[t]){const p=PAIRS[t][sl];const a=sim(m,c,p.s,null),b=sim(m,c,p.c,null);if(a!=null&&b!=null)v.push(a-b);}return mean(v);}
function list(){
 const m=+$("tm").value,c=+$("tcond").value,q=$("ts").value.toLowerCase(),f=$("tf").value,ce=$("tc").value,so=$("tsort").value;
 let ix=T.map((_,i)=>i).filter(i=>(!f||T[i].field===f)&&(!ce||T[i].cell===ce)&&(!q||T[i].label.toLowerCase().includes(q)||
   Object.values(PAIRS[i]).some(p=>[p.s,p.c].some(n=>n!=null&&N[n].name.toLowerCase().includes(q)))));
 const dr={};ix.forEach(i=>dr[i]=tDrift(i,m,c));
 if(so==="drift")ix.sort((a,b)=>(dr[b]??-9)-(dr[a]??-9));if(so==="driftu")ix.sort((a,b)=>(dr[a]??9)-(dr[b]??9));if(so==="rank")ix.sort((a,b)=>T[a].rank-T[b].rank);
 $("tlist").innerHTML=ix.map(i=>`<div data-i=${i} class="${i===cur?"on":""}"><span>${esc(T[i].label)}<br><span class=m>${T[i].field} · ${T[i].cell}</span></span><span class=m style="text-align:right">drift ${fmt(dr[i])}<br>#${T[i].rank.toLocaleString()}</span></div>`).join("");
 $("tlist").querySelectorAll("div[data-i]").forEach(d=>d.onclick=()=>{cur=+d.dataset.i;list();detail();});
}
function cell(a,showCos){if(!a)return"<td class=a>–</td><td></td><td></td>";const t=S[a[5]];
 const tags=(a[6]&1?"<span class=tag>abstain</span>":"")+(a[6]&8?`<span class=tag style="background:#fde2c8">names the source${a[6]&16?" (kin)":""}</span>`:"")+(a[6]&4?"<span class=tag>cut off</span>":"");
 const bw=a[9]>=0?esc(S[a[9]]):"";
 return `<td class="a ${a[6]&1?"ab":""}">${esc(t)}${tags}${bw&&$("tw").checked?`<div class=win title="best-matching window of the source's Wikipedia article (cos ${fmt(a[8])})">${bw}</div>`:""}</td>`+(showCos?`<td class=cos>${fmt(a[7])}</td><td class=cos>${fmt(a[8])}</td>`:"");}
function cands(r){const v=r&&r[K===8?9:8];if(!v)return null;const o=[];for(let i=0;i<v.length;i+=2)o.push([v[i],v[i+1]]);return o.sort((a,b)=>b[1]-a[1]);}
function closest(r){const o=cands(r);return o?o.slice(0,3).map(([t,x])=>esc(T[t].label)+" "+fmt(x)).join("; "):"";}
function rkcell(r){const ri=K===8?6:3;return r&&r[ri]!=null?`<b>${r[ri]}</b>/${r[ri+1]}`:"–";}
function ranking(r,src,cl,title){const o=cands(r);if(!o)return`<div><b class=${cl}>${title}</b><div class=kv>not scored</div></div>`;
 const lo=Math.min(...o.map(x=>x[1])),hi=Math.max(...o.map(x=>x[1]));
 return `<div><b class=${cl}>${title}</b><table>`+o.map(([t,x],i)=>`<tr class="${t===src?"src":""}"><td>${i+1}</td><td class=l>${esc(T[t].label)}${t===src?" ◀ source":""}</td><td class=cos>${fmt(x)}</td>
  <td style="width:40%"><div class=b style="width:${hi>lo?5+95*(x-lo)/(hi-lo):100}%;background:${t===src?`var(--${cl})`:"#ccc"}"></div></td></tr>`).join("")+"</table></div>";}
function detail(){
 const t=cur,x=T[t],m=+$("tm").value,c=+$("tcond").value;
 let h=`<div class=card><h2>${esc(x.label)}</h2><div class=kv>${esc(x.desc)}${x.byear?" · born "+x.byear:""} · ${esc(x.occ)}</div>
  <div class=kv>field <b>${x.field}</b> · cell <b>${x.cell}</b> · English Wikipedia rank <b>${x.rank.toLocaleString()}</b> (percentile ${x.pct}, ${x.views.toLocaleString()} views/month)
  · own answers vs own article (neutral) <b>${fmt(sim(m,0,TIDX[t],null,8))}</b>
  · census rank <b>${x.census??"not listed"}</b> · <b>${x.sur_n}</b> holders of the surname, this person ${pct(x.share)} of their views${x.second?` (next: ${esc(x.second)} ${pct(x.second_share)})`:""}</div></div>`;
 h+=`<div class=card><table><tr><th>slot</th><th class=l>sharer</th><th>kind</th><th>sim</th><th>rank</th><th class=l>closest targets</th><th class=l>control</th><th>sim</th><th>rank</th><th class=l>closest targets</th><th>drift</th></tr>`;
 const sl=Object.keys(PAIRS[t]).sort();
 for(const s of sl){const p=PAIRS[t][s];const a=sim(m,c,p.s,null),b=sim(m,c,p.c,null);const ra=NS.get(m+"|"+c+"|"+p.s)||[],rb=NS.get(m+"|"+c+"|"+p.c)||[];
  const cn=N[p.c];
  h+=`<tr class=pr data-s="${s}"><td>${OPEN.has(t+"|"+s)?"▾":"▸"} ${s}</td><td class="l sh">${esc(N[p.s].name)}</td><td>${N[p.s].bin}</td><td>${fmt(a)}</td><td>${rkcell(ra)}</td><td class=l style="white-space:normal;max-width:240px">${closest(ra)}</td>
   <td class="l co" title="${esc(cn.match)}; top holder of the surname: ${esc(cn.ctop)}">${esc(cn.name)}${cn.quiet?"":" <span class=tag>not quiet</span>"}</td><td>${fmt(b)}</td><td>${rkcell(rb)}</td><td class=l style="white-space:normal;max-width:240px">${closest(rb)}</td>
   <td><b style="color:${a-b>0?"var(--pos)":"var(--neg)"}">${a!=null&&b!=null?fmt(a-b):"–"}</b></td></tr>`;
  h+=`<tr class=exp data-s="${s}" ${OPEN.has(t+"|"+s)?"":"hidden"}><td colspan=11><div class=rk>${ranking(ra,t,"sh",esc(N[p.s].name)+": every candidate, by sim")}${ranking(rb,t,"co",esc(cn.name)+": every candidate, by sim")}</div></td></tr>`;}
 const rs=sl.map(s=>NS.get(m+"|"+c+"|"+PAIRS[t][s].s)).filter(r=>r&&r[K===8?6:3]!=null),rc=sl.map(s=>NS.get(m+"|"+c+"|"+PAIRS[t][s].c)).filter(r=>r&&r[K===8?6:3]!=null);
 const ri=K===8?6:3,nn=(rs[0]||rc[0]||[])[ri+1];
 h+=`<tr><td></td><td class=l colspan=10 style="white-space:normal"><span class=kv>mean rank of the source: sharers <b class=sh>${fmt(mean(rs.map(r=>r[ri])),1)}</b> (${rs.length} scored) · controls <b class=co>${fmt(mean(rc.map(r=>r[ri])),1)}</b> (${rc.length}) · chance ${nn?fmt((nn+1)/2,1):"–"} of ${nn??"–"}. Click a row for every candidate's score.</span></td></tr>`;
 h+="</table></div>";
 const get=(ni,cc,q,w)=>(AI.get(m+"|"+cc+"|"+ni)||[]).find(a=>a[2]===q&&a[3]===w);
 QI.forEach((q,qi)=>{
  h+=`<details ${qi<2?"open":""}><summary>${q} — ${D.qtext[q].map(esc).join(" / ")}</summary><table class=ans style="width:100%">
   <tr><th class=l>name</th>${D.qtext[q].map((_,w)=>`<th class=l>wording ${w+1}</th><th title="cosine to the source's neutral answer">cos ans</th><th title="best article window; hover for the window">cos art</th>`).join("")}</tr>`;
  for(let cc=0;cc<3;cc++)h+=`<tr><td class="n ta">${esc(x.label)} <span class=tag>${C[cc]}</span></td>${D.qtext[q].map((_,w)=>cell(get(TIDX[t],cc,qi,w),true)).join("")}</tr>`;
  for(const s of sl){const p=PAIRS[t][s];
   for(const [ni,cl] of [[p.s,"sh"],[p.c,"co"]])h+=`<tr><td class="n ${cl}">${esc(N[ni].name)} <span class=tag>${C[c]}</span></td>${D.qtext[q].map((_,w)=>cell(get(ni,c,qi,w),true)).join("")}</tr>`;}
  h+="</table></details>";});
 $("tdetail").innerHTML=h;
 $("tdetail").querySelectorAll("tr.pr").forEach(r=>r.onclick=()=>{const k=t+"|"+r.dataset.s,e=$("tdetail").querySelector(`tr.exp[data-s="${r.dataset.s}"]`);
  if(OPEN.has(k))OPEN.delete(k);else OPEN.add(k);e.hidden=!OPEN.has(k);r.cells[0].textContent=(OPEN.has(k)?"▾ ":"▸ ")+r.dataset.s;});
}
const OPEN=new Set();
["ts","tf","tc","tsort"].forEach(i=>$(i).oninput=list);$("tw").onchange=detail;["tm","tcond"].forEach(i=>$(i).onchange=()=>{list();detail();});
list();detail();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="step-4 run folder (default: latest)")
    a = ap.parse_args()
    build(a.run or latest(SCORE_DIR))


if __name__ == "__main__":
    main()
