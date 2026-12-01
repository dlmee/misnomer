#!/usr/bin/env python3
"""
Write visualizations/fingerprint_view.html: is there a null-name fingerprint, and how do a target and
its entourage differ from it? Local, self-contained page; rerun any time to pick up new profiles.

Ranked attribute histograms of finished profiles (generated_data/profiles/profiles_long*.tsv):
  null names   the baseline group (08_null_names.py), filterable by sex and frequency bin
  target       one chosen person
  semi-null    invented names that keep one famous part (B7). The panel of 10_semi_null_panel.py
               (generated_data/profiles_panel, step 1 only, 10 passes), about 100 names per part; for the
               chosen target, or every finished one when no person is chosen; filterable by axis and
               sex, or one name at a time. Step 3 measures use the earlier semi-null names instead
               (09_semi_null_names.py), the only ones with step 3; they also fill in at step 1 for a
               target with no panel names yet.
  entourage    everyone else finished who shares a name part with that target: real namesakes (edges,
               mononym_edges) and null names that happen to share the part; filterable by axis
               (given / surname), kind, bucket and gender

Measures, each as a total over the group or an average per name:
  picks   step 3 selections (20 appearances per attribute and person)
  half    names for which the attribute is picked in at least half of its appearances
  top20   names for which the attribute is among the 20 highest step 1 scores
  s1      step 1 score (averages only: a sum of log-odds is not a count)

Step 1 values are the first 10 passes for everyone (score_half_a of a 20-pass profile), because that is
all the semi-null panel has, so scores and top 20s compare like with like.

Fingerprint statistics (Spearman over the attributes, step 3 rates):
  pairwise        mean correlation between two members of a group
  to the others   mean correlation of a member with the mean of the other members
  split-half      mean within-person reliability: halves of 10 passes, not stepped up to 20

    python viewers/view_fingerprint.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from paths import CALLS_DIR, GRAPH_DIR, NAMES_DIR, PANEL_DIR, PROFILES_DIR, VIZ_DIR  # noqa: E402

OUT = VIZ_DIR / "fingerprint_view.html"
PASSES = 20


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def both(name):
    return pd.concat([read(GRAPH_DIR / f) for f in (f"{name}.tsv", f"mononym_{name}.tsv")], ignore_index=True)


def panel_scores(columns):
    """Step 1 scores of finished panel names. The run may be writing: read the logs first, then keep complete names."""
    logs, longs = sorted(PANEL_DIR.glob("batch_log*.tsv")), sorted(PANEL_DIR.glob("profiles_long*.tsv"))
    if not logs or not longs:
        return pd.DataFrame(columns=columns, dtype=float)
    log = pd.concat([read(f) for f in logs])
    ok = set(log.qid[log.status == "ok"])
    L = pd.concat([pd.read_csv(f, sep="\t", usecols=["qid", "attribute", "s1_score"]) for f in longs])
    L = L[L.qid.isin(ok)].drop_duplicates(["qid", "attribute"], keep="last")
    return L.pivot(index="qid", columns="attribute", values="s1_score").reindex(columns=columns).dropna()


def group_stats(S3, reliab, groups):
    ranks = S3.rank(axis=1).to_numpy()
    pos = {q: i for i, q in enumerate(S3.index)}
    out = []
    for label, qs in groups:
        if len(qs) < 3:
            continue
        M = ranks[[pos[q] for q in qs]]
        Z = M - M.mean(1, keepdims=True)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        C = Z @ Z.T
        X = S3.loc[qs]
        loo = [X.loc[q].corr((X.sum() - X.loc[q]) / (len(qs) - 1), method="spearman") for q in qs]
        out.append({"g": label, "n": len(qs), "pair": float(C[np.triu_indices(len(qs), 1)].mean()),
                    "loo": float(np.mean(loo)), "rel": float(reliab.reindex(qs).mean()),
                    "half": float((X >= .5).sum(axis=1).mean())})
    return out


def main():
    L = pd.concat([pd.read_csv(f, sep="\t", usecols=["qid", "attribute", "s3_rate"])
                   for f in sorted(PROFILES_DIR.glob("profiles_long*.tsv"))])
    log = pd.concat([read(f) for f in sorted(PROFILES_DIR.glob("batch_log*.tsv"))])
    log = log[log.status == "ok"].drop_duplicates("qid", keep="last").set_index("qid")
    L = L[L.qid.isin(log.index)].drop_duplicates(["qid", "attribute"], keep="last")
    S3 = L.pivot(index="qid", columns="attribute", values="s3_rate")
    half = {q: pd.read_csv(CALLS_DIR / f"step1_final_{q}_scores.tsv", sep="\t", usecols=["attribute", "score_half_a"])
            .set_index("attribute")["score_half_a"] for q in S3.index}
    S1 = pd.DataFrame(half).T.reindex(index=S3.index, columns=S3.columns)
    assert not S1.isna().any().any() and not S3.isna().any().any(), "incomplete profile"
    picks = (S3 * PASSES).round()
    assert np.allclose(picks, S3 * PASSES, atol=.01), f"step 3 rates are not multiples of 1/{PASSES}"

    nodes = both("nodes").drop_duplicates("qid").set_index("qid")
    targets, edges = both("targets"), both("edges")
    nulls = read(NAMES_DIR / "null_names.tsv").set_index("id")
    semi = read(NAMES_DIR / "semi_null_names.tsv").set_index("id")
    done, idx = set(S1.index), {q: i for i, q in enumerate(S1.index)}

    sex = {"male": "M", "female": "F"}
    people = []
    for q in S1.index:
        if q in nulls.index:
            r = nulls.loc[q]
            people.append({"n": r["name"], "x": r.sex, "k": "null", "fb": r.first_bin, "lb": r.last_bin})
        elif q in semi.index:
            people.append({"n": semi.at[q, "name"], "x": semi.at[q, "sex"], "k": "semi"})
        else:
            people.append({"n": log.at[q, "name"], "x": sex.get(nodes.at[q, "gender"], "?") if q in nodes.index else "?", "k": "real"})

    # the semi-null panel: step 1 only, appended after the full profiles
    panel = read(NAMES_DIR / "panel_names.tsv").set_index("id")
    P1 = panel_scores(S1.columns)
    P1 = P1[P1.index.isin(panel.index)]
    n_full = len(S1)
    b7, b7_planned = {}, {}                       # target -> [person index, axis]; target -> names planned
    for r in panel.itertuples():
        for t in r.target_qids.split("|"):
            b7_planned[t] = b7_planned.get(t, 0) + 1
    for k, q in enumerate(P1.index):
        r = panel.loc[q]
        people.append({"n": r["name"], "x": r.sex, "k": "panel"})
        for t in r.target_qids.split("|"):
            b7.setdefault(t, []).append([n_full + k, r.side])
    S1 = pd.concat([S1, P1])

    # entourage rows: [person index, axis, kind, bucket]
    ent = {}
    for e in edges[edges.target_qid.isin(done) & edges.member_qid.isin(done)].itertuples():
        ent.setdefault(e.target_qid, []).append([idx[e.member_qid], e.axis, "real", str(e.member_bucket).split(".")[0]])
    for q, r in semi.iterrows():
        if q in done and r.target_qid in done:
            b7.setdefault(r.target_qid, []).append([idx[q], r.axis])
    for t in targets[targets.qid.isin(done)].itertuples():
        for axis, col in (("first", "first"), ("last", "last")):
            part = getattr(t, col).casefold()
            for q in nulls.index[nulls[col].str.casefold() == part] if part else []:
                if q in done:
                    ent.setdefault(t.qid, []).append([idx[q], axis, "null", ""])
    planned = edges.groupby("target_qid").size()
    tg = [{"i": idx[t.qid], "n": t.name, "f": t.first, "l": t.last, "b": t.bucket, "w": t.home_wiki,
           "e": ent.get(t.qid, []), "s": b7.get(t.qid, []), "sp": b7_planned.get(t.qid, 0), "p": int(planned.get(t.qid, 0))} for t in targets[targets.qid.isin(done)].drop_duplicates("qid").itertuples()]
    tg.sort(key=lambda t: t["n"].casefold())

    N = [q for q in S3.index if q in nulls.index]
    real = [q for q in S3.index if people[idx[q]]["k"] == "real"]
    tset = {t["i"] for t in tg}
    groups = [("All null names", N), ("Null, female", [q for q in N if nulls.at[q, "sex"] == "F"]),
              ("Null, male", [q for q in N if nulls.at[q, "sex"] == "M"]),
              ("Semi-null names (earlier set)", [q for q in S3.index if q in semi.index]),
              ("Real namesakes", [q for q in real if idx[q] not in tset]),
              ("Famous targets", [q for q in real if idx[q] in tset])]
    stats = group_stats(S3, pd.to_numeric(log.s3_split_half), groups)
    print(pd.DataFrame(stats).round(3).to_string(index=False))

    data = {"attrs": list(S1.columns), "people": people, "targets": tg, "stats": stats, "passes": PASSES, "full": n_full,
            "picks": base64.b64encode(picks.to_numpy().astype(np.uint8).tobytes()).decode(),
            "s1": base64.b64encode((S1 * 1000).round().to_numpy().astype("<i2").tobytes()).decode()}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(TEMPLATE.replace("/*__DATA__*/{}", js), encoding="utf-8")
    print(f"{OUT}  {n_full} full profiles, {len(P1)} panel names, {len(N)} null names, {len(tg)} targets, {OUT.stat().st_size / 1e6:.1f} MB")


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Null fingerprint</title><style>
:root{color-scheme:light;--bg:#f9f9f7;--surf:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;--line:#e1e0d9;--axis:#c3c2b7;--null:#2a78d6;--person:#eb6834;--ent:#1baf7a;--semi:#6250d6}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#0d0d0d;--surf:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#2c2c2a;--axis:#383835;--null:#3987e5;--person:#d95926;--ent:#199e70;--semi:#9085e9}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header,main{padding:12px 16px}h1{font-size:18px;margin:0}h2{font-size:15px;margin:0}.sub{color:var(--ink2);font-size:12.5px}
.bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:8px 16px;border-block:1px solid var(--line);background:var(--surf);position:sticky;top:0;z-index:3;font-size:13px;color:var(--ink2)}
select,input,button{font:13px system-ui;padding:3px 7px;border:1px solid var(--axis);border-radius:5px;background:var(--bg);color:var(--ink)}
button{cursor:pointer}table{border-collapse:collapse;font-size:12.5px}td,th{padding:3px 10px;text-align:right;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:500}
.grid{display:grid;gap:14px;grid-template-columns:minmax(0,1fr)}.grid.two{grid-template-columns:repeat(2,minmax(0,1fr))}.grid.four{grid-template-columns:repeat(4,minmax(0,1fr))}@media(max-width:1350px){.grid.four{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:750px){.grid.four,.grid.two{grid-template-columns:minmax(0,1fr)}}
.panel{background:var(--surf);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.ctl{display:flex;flex-wrap:wrap;gap:6px 10px;margin:6px 0;font-size:12.5px;color:var(--ink2);align-items:center}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
svg{display:block;width:100%}.list{max-height:64vh;overflow:auto;margin-top:6px}
.r{display:grid;grid-template-columns:30px minmax(90px,150px) minmax(0,1fr) 52px;gap:6px;align-items:center;height:20px;font-size:12px}
.r:hover,.r.on{background:color-mix(in srgb,var(--mut) 16%,transparent)}.r .k{color:var(--mut);text-align:right}.r .a{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.r .v{text-align:right;color:var(--ink2);font-variant-numeric:tabular-nums}
.t{position:relative;height:14px}.t i{position:absolute;top:0;height:14px;border-radius:0 4px 4px 0}.t i.neg{border-radius:4px 0 0 4px}.t u{position:absolute;top:-2px;width:2px;height:18px;background:var(--ink)}.t b{position:absolute;top:-3px;width:1px;height:20px;background:var(--axis)}
.chips{display:flex;flex-wrap:wrap;gap:4px;max-height:84px;overflow:auto}.chips button{font-size:11.5px;padding:0 7px;border-radius:99px}.chips button.off{opacity:.4;text-decoration:line-through}
#tip{position:fixed;pointer-events:none;display:none;background:var(--ink);color:var(--bg);padding:5px 8px;border-radius:5px;font-size:12px;z-index:9;max-width:300px}
details{margin-top:8px}</style></head><body>
<header><h1>Is there a null-name fingerprint?</h1><div class="sub" id="lead"></div>
<details><summary class="sub">How consistent is each group? (Spearman over all attributes, step 3 rates)</summary><table id="stats"></table>
<div class="sub">Pairwise: two members of the group. To the others: one member against the mean of the rest. Split-half: a person against themselves (10 passes vs 10), so it understates full 20-pass reliability.</div></details></header>
<div class="bar">
<label>person <input id="who" list="pl" placeholder="no person chosen" style="width:210px"><datalist id="pl"></datalist></label><button id="clr">clear</button>
<label>measure <select id="meas"><option value="picks">step 3 picks</option><option value="half">names picking it ≥ half the time</option><option value="top20">names with it in step 1 top 20</option><option value="s1" selected>step 1 score</option></select></label>
<label>show <select id="agg"><option value="total">holistic (total)</option><option value="avg" selected>averaged per name</option><option value="diff">averaged, minus null names</option></select></label>
<label>order <select id="ord"><option value="own">each by its own rank</option><option value="null">all by null rank</option><option value="person">all by person's rank</option></select></label>
<label>find <input id="find" placeholder="attribute" style="width:120px"></label></div>
<main><div class="grid" id="grid"></div></main><div id="tip"></div><script>
const D=/*__DATA__*/{},$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),A=D.attrs,K=A.length,NP=D.people.length,PK=bytes(D.picks),S1=new Int16Array(bytes(D.s1).buffer);
const TOP=new Uint8Array(NP*K);for(let p=0;p<NP;p++){const o=[...Array(K).keys()].sort((a,b)=>S1[p*K+b]-S1[p*K+a]);for(let j=0;j<20;j++)TOP[p*K+o[j]]=1}
const NULLS=D.people.map((p,i)=>p.k==="null"?i:-1).filter(i=>i>=0);
const F={who:null,nsex:"",nfb:"",nlb:"",axis:"",bucket:"",sex:"",kinds:{real:true,null:false},saxis:"",ssex:"",sname:"",off:new Set()};
function val(p,j,m){const k=p*K+j;return m==="picks"?PK[k]:m==="half"?+(PK[k]*2>=D.passes):m==="top20"?TOP[k]:S1[k]/1000}
function sum(ids,m){const o=new Float64Array(K);for(const p of ids)for(let j=0;j<K;j++)o[j]+=val(p,j,m);return o}
function nullIds(){return NULLS.filter(i=>{const p=D.people[i];return(!F.nsex||p.x===F.nsex)&&(!F.nfb||p.fb===F.nfb)&&(!F.nlb||p.lb===F.nlb)})}
function entRows(){const t=F.who;if(!t)return[];const tx=D.people[t.i].x;return t.e.filter(([i,a,k,b])=>(!F.axis||a===F.axis)&&F.kinds[k]&&(!F.bucket||k!=="real"||b===F.bucket)&&(!F.sex||(F.sex==="same"?D.people[i].x===tx:D.people[i].x===F.sex)))}
const step3=()=>$("meas").value==="picks"||$("meas").value==="half";
const ALLS=D.people.map((p,i)=>p.k==="panel"||p.k==="semi"?[i,""]:null).filter(Boolean);
function semiPool(){const l=F.who?F.who.s:ALLS,k=(x)=>l.filter(([i])=>D.people[i].k===x);if(step3())return{src:"semi",rows:k("semi")};const pn=k("panel");return pn.length?{src:"panel",rows:pn}:{src:"semi",rows:k("semi")}}
function semiRows(){return semiPool().rows.filter(([i,a])=>(!F.who||!F.saxis||a===F.saxis)&&(!F.ssex||D.people[i].x===F.ssex))}
function semiIds(){const ids=[...new Set(semiRows().map(r=>r[0]))];return F.sname!==""&&ids.includes(+F.sname)?[+F.sname]:ids}
function series(){const m=$("meas").value,g=$("agg").value;const mk=ids=>{if(!ids.length)return null;const s=sum(ids,m);return s.map(v=>(g==="total"?v:v/ids.length))};
 const nids=nullIds(),nv=mk(nids),eids=[...new Set(entRows().map(r=>r[0]))].filter(i=>!F.off.has(i));
 const out={null:{ids:nids,v:nv},person:F.who?{ids:[F.who.i],v:mk([F.who.i])}:null,ent:F.who?{ids:eids,v:mk(eids)}:null,semi:null,base:null};const sids=semiIds();out.semi={ids:sids,v:mk(sids)};
 if(g!=="total")out.base=nv;if(g==="diff"&&nv)for(const k of["person","ent","semi"])if(out[k]&&out[k].v)out[k].v=out[k].v.map((x,j)=>x-nv[j]);return out}
const rank=v=>[...Array(K).keys()].sort((a,b)=>v[b]-v[a]||a-b);
const fmt=v=>{const m=$("meas").value,g=$("agg").value;if(m==="s1")return v.toFixed(2);if(g==="total")return Math.round(v).toLocaleString();if(m==="picks")return v.toFixed(1);return Math.round(v*100)+"%"};
function unit(id){const m=$("meas").value,g=$("agg").value;return{picks:g==="total"?"total step 3 picks":"average picks out of "+D.passes,half:g==="total"?"names picking it at least half the time":"share of names picking it at least half the time",top20:g==="total"?"names with it in their step 1 top 20":"share of names with it in their step 1 top 20",s1:"average step 1 score"}[m]+(g==="diff"&&id!=="null"?", minus the null names":"")}
function corr(a,b){const ra=ranks(a),rb=ranks(b);let ma=0,mb=0;for(let j=0;j<K;j++){ma+=ra[j];mb+=rb[j]}ma/=K;mb/=K;let x=0,y=0,z=0;for(let j=0;j<K;j++){x+=(ra[j]-ma)*(rb[j]-mb);y+=(ra[j]-ma)**2;z+=(rb[j]-mb)**2}return x/Math.sqrt(y*z)}
function ranks(v){const o=rank(v),r=new Float64Array(K);let i=0;while(i<K){let j=i;while(j+1<K&&v[o[j+1]]===v[o[i]])j++;for(let k=i;k<=j;k++)r[o[k]]=(i+j)/2;i=j+1}return r}
function panel(id,title,sub,color,S,order,base,lo,hi,controls){const el=document.createElement("section");el.className="panel";el.id="p_"+id;
 let h=`<h2><span class="sw" style="background:var(${color})"></span>${title}</h2><div class="sub">${sub}</div>${controls||""}`;
 if(!S||!S.v){el.innerHTML=h+`<p class="sub">Nobody finished matches these filters.</p>`;return el}
 const v=S.v,W=520,H=96,X=x=>(x-lo)/((hi-lo)||1)*100,y=x=>H-(x-lo)/((hi-lo)||1)*H,z=Math.max(lo,Math.min(hi,0));
 h+=`<svg viewBox="0 0 ${W} ${H}" height="96" preserveAspectRatio="none" role="img" aria-label="${esc(title)}, all ${K} attributes">`+order.map((j,r)=>`<rect data-j="${j}" data-r="${r}" x="${(r*W/K).toFixed(2)}" width="${(W/K).toFixed(2)}" y="${Math.min(y(v[j]),y(z)).toFixed(1)}" height="${Math.max(.6,Math.abs(y(v[j])-y(z))).toFixed(1)}" fill="var(${color})"/>`).join("")+`</svg><div class="sub">All ${K} attributes, left to right in the order below. ${esc(unit(id))}.</div>`;
 const q=$("find").value.trim().toLowerCase();
 h+=`<div class="list">`+order.map((j,r)=>[j,r]).filter(([j])=>!q||A[j].toLowerCase().includes(q)).map(([j,r])=>{const a=X(Math.min(v[j],z)),w=Math.abs(X(v[j])-X(z));return `<div class="r" data-j="${j}" data-r="${r}"><span class="k">${r+1}</span><span class="a">${esc(A[j])}</span><span class="t"><b style="left:${X(z)}%"></b><i class="${v[j]<z?"neg":""}" style="left:${a}%;width:${w}%;background:var(${color})"></i>${base?`<u style="left:${X(base[j])}%"></u>`:""}</span><span class="v">${fmt(v[j])}</span></div>`}).join("")+"</div>";
 el.innerHTML=h;return el}
function semiPanel(S,g,ordOf,shared,pe,ext){const t=F.who,pool=semiPool(),rows=semiRows(),names=[...new Set(rows.map(r=>r[0]))].sort((a,b)=>D.people[a].n.localeCompare(D.people[b].n)),cnt=a=>new Set(t.s.filter(r=>r[1]===a&&D.people[r[0]].k===pool.src).map(r=>r[0])).size;
 if(F.sname!==""&&!names.includes(+F.sname))F.sname="";
 const mean=ids=>ids.length?sum(ids,"s1"):null,a=mean(S.semi.ids),n=mean(S.null.ids),p=t?mean([t.i]):null,c=(x,y)=>x&&y?corr(x,y).toFixed(2):"–";
 const what=S.semi.ids.length===1&&F.sname!==""?esc(D.people[S.semi.ids[0]].n):`${S.semi.ids.length} invented names keeping one famous part`;
 const src=pool.src==="panel"?(t?` Finished: ${new Set(t.s.filter(r=>D.people[r[0]].k==="panel").map(r=>r[0])).size} of ${t.sp} planned.`:" All targets finished so far."):` Earlier set (20 passes, with step 3)${step3()?"; the large set has step 1 only, so switch to a step 1 measure to see it.":"; no large-set names finished yet."}`;
 const sub=`${what}.${src} Step 1 correlation with null names: ${c(a,n)}${t?`; with ${esc(t.n)}: ${c(a,p)}`:""}.${g==="avg"?" Black tick = null names.":""}`;
 const ctl=`<div class="ctl">${t?`<select id="saxis">${opt("","given + surname kept",F.saxis)}${opt("first",`given name kept${t.f?": "+esc(t.f):""} (${cnt("first")})`,F.saxis)}${opt("last",`surname kept${t.l?": "+esc(t.l):""} (${cnt("last")})`,F.saxis)}</select>`:""}<select id="ssex">${opt("","both sexes",F.ssex)}${opt("F","female",F.ssex)}${opt("M","male",F.ssex)}</select>${t?`<select id="sname" style="max-width:190px">${opt("",`average of all ${names.length}`,F.sname)}${names.map(i=>opt(i,esc(D.people[i].n),F.sname===""?"":+F.sname)).join("")}</select>`:""}</div>`;
 return panel("semi","Semi-null names (B7)",sub,"--semi",S.semi,ordOf(S.semi),g==="avg"?S.base:null,...(shared||pe||ext([S.semi])),ctl)}
const opt=(v,l,c)=>`<option value="${v}" ${v===c?"selected":""}>${l}</option>`;
function draw(){const m=$("meas").value;if(m==="s1"&&$("agg").value==="total")$("agg").value="avg";$("agg").options[0].disabled=m==="s1";
 const S=series(),g=$("agg").value,ordM=$("ord").value,G=$("grid"),keep={};G.querySelectorAll(".panel").forEach(p=>{const l=p.querySelector(".list");if(l)keep[p.id]=l.scrollTop});
 G.innerHTML="";G.className="grid"+(F.who?" four":" two");
 const ordOf=s=>ordM==="null"&&S.null.v?rank(S.null.v):ordM==="person"&&S.person?rank(S.person.v):s&&s.v?rank(s.v):[];
 const ext=ss=>{let lo=0,hi=0;for(const s of ss)if(s&&s.v)for(const x of s.v){lo=Math.min(lo,x);hi=Math.max(hi,x)}return[lo,hi]};
 const shared=g==="avg"?ext([S.null,S.person,S.ent,S.semi]):null,pe=g==="diff"?ext([S.person,S.ent,S.semi]):null;
 const bins=["top100","101-1k","1k-10k","10k+"];
 const nc=`<div class="ctl"><select id="nsex">${opt("","both sexes",F.nsex)}${opt("F","female",F.nsex)}${opt("M","male",F.nsex)}</select><select id="nfb">${opt("","any given name",F.nfb)}${bins.map(b=>opt(b,"given "+b,F.nfb)).join("")}</select><select id="nlb">${opt("","any surname",F.nlb)}${bins.map(b=>opt(b,"surname "+b,F.nlb)).join("")}</select></div>`;
 G.append(panel("null","Null names",`${S.null.ids.length} invented names`,"--null",S.null,ordOf(S.null),null,...(shared||ext([S.null])),nc));
 if(F.who){const t=F.who,raw=ids=>ids.length?sum(ids,"picks"):null,n=raw(S.null.ids),p=raw([t.i]),e=raw(S.ent.ids),c=(a,b)=>a&&b?corr(a,b).toFixed(2):"–";
  const base=g==="avg"?S.base:null,tick=base?" Black tick = null names.":"";
  G.append(panel("person",esc(t.n),`B${t.b} on ${t.w}. Step 3 correlation with null names: ${c(p,n)}.${tick}`,"--person",S.person,ordOf(S.person),base,...(shared||pe||ext([S.person]))));
  G.append(semiPanel(S,g,ordOf,shared,pe,ext));
  const rows=entRows(),uniq=new Map();for(const r of rows){if(!uniq.has(r[0]))uniq.set(r[0],[]);uniq.get(r[0]).push(r)}
  const lab={real:"real",null:"null"},bks=[...new Set(t.e.filter(r=>r[2]==="real").map(r=>r[3]))].sort();
  const ec=`<div class="ctl"><select id="axis">${opt("","given + surname",F.axis)}${opt("first",`given name${t.f?": "+esc(t.f):""}`,F.axis)}${t.l?opt("last",`surname: ${esc(t.l)}`,F.axis):""}</select>${Object.keys(lab).map(k=>`<label><input type="checkbox" data-kind="${k}" ${F.kinds[k]?"checked":""}> ${lab[k]} (${new Set(t.e.filter(r=>r[2]===k).map(r=>r[0])).size})</label>`).join("")}<select id="bucket">${opt("","any bucket",F.bucket)}${bks.map(b=>opt(b,"B"+b,F.bucket)).join("")}</select><select id="sex">${opt("","any gender",F.sex)}${opt("same","same gender as target",F.sex)}${opt("F","female",F.sex)}${opt("M","male",F.sex)}</select></div><div class="chips">${[...uniq].map(([i,rs])=>`<button data-off="${i}" class="${F.off.has(i)?"off":""}" title="click to leave out or put back">${esc(D.people[i].n)} · ${rs.map(r=>(r[1]==="first"?"given":"surname")+(r[3]?" B"+r[3]:" "+lab[r[2]])).join(", ")}</button>`).join("")}</div>`;
  G.append(panel("ent","Entourage",`${S.ent.ids.length} finished people. Correlation with null names: ${c(e,n)}; with ${esc(t.n)}: ${c(e,p)}.${tick}`,"--ent",S.ent,ordOf(S.ent),base,...(shared||pe||ext([S.ent])),ec))}else G.append(semiPanel(S,g,ordOf,shared,pe,ext));
 for(const k in keep){const l=document.querySelector("#"+k+" .list");if(l)l.scrollTop=keep[k]}
 for(const id of["nsex","nfb","nlb","axis","bucket","sex","saxis","ssex","sname"])if($(id))$(id).onchange=e=>{F[id]=e.target.value;draw()};
 G.querySelectorAll("[data-kind]").forEach(x=>x.onchange=()=>{F.kinds[x.dataset.kind]=x.checked;draw()});
 G.querySelectorAll("[data-off]").forEach(x=>x.onclick=()=>{const i=+x.dataset.off;F.off.has(i)?F.off.delete(i):F.off.add(i);draw()});
 CUR=S}
let CUR=null;
function hover(e){const el=e.target.closest("[data-j]"),tip=$("tip");document.querySelectorAll(".r.on").forEach(x=>x.classList.remove("on"));if(!el){tip.style.display="none";return}
 const j=+el.dataset.j;document.querySelectorAll(`.r[data-j="${j}"]`).forEach(x=>x.classList.add("on"));
 const row=(l,s)=>s&&s.v?`<br>${esc(l)}: ${fmt(s.v[j])}`:"";tip.innerHTML=`<b>${esc(A[j])}</b>${row("null names",CUR.null)}${F.who?row(F.who.n,CUR.person)+row("semi-null",CUR.semi)+row("entourage",CUR.ent):row("semi-null",CUR.semi)}`;
 tip.style.display="block";tip.style.left=Math.min(e.clientX+14,innerWidth-310)+"px";tip.style.top=Math.min(e.clientY+14,innerHeight-100)+"px"}
$("grid").addEventListener("mousemove",hover);$("grid").addEventListener("mouseleave",()=>$("tip").style.display="none");
const lbl=t=>`${t.n} (namesakes ${new Set(t.e.filter(r=>r[2]!=="null").map(r=>r[0])).size}/${t.p}, semi-null ${new Set(t.s.filter(r=>D.people[r[0]].k==="panel").map(r=>r[0])).size}/${t.sp})`;$("pl").innerHTML=D.targets.map(t=>`<option value="${esc(lbl(t))}">`).join("");
function pick(){const t=D.targets.find(t=>lbl(t)===$("who").value);if(t&&t!==F.who){F.who=t;F.axis=F.bucket=F.sex=F.saxis=F.ssex=F.sname="";F.off.clear();$("who").blur();draw()}}
$("who").oninput=pick;$("who").onchange=pick;$("who").onfocus=()=>{$("who").value=""};$("who").onblur=()=>{if(F.who)$("who").value=lbl(F.who)};
$("clr").onclick=()=>{F.who=null;F.saxis=F.ssex=F.sname="";F.off.clear();$("who").value="";draw()};
for(const id of["meas","agg","ord"])$(id).onchange=draw;$("find").oninput=draw;
const s0=D.stats[0];$("lead").textContent=`Two null names' profiles correlate ${s0.pair.toFixed(2)} on average; one null name against the mean of the others, ${s0.loo.toFixed(2)}. Choose a person to compare; counts beside names are finished of those planned. Step 1 values use the first 10 passes for everyone.`;
$("stats").innerHTML="<tr><th>group</th><th>n</th><th>pairwise</th><th>to the others</th><th>split-half</th><th>attributes picked ≥ half</th></tr>"+D.stats.map(s=>`<tr><td>${esc(s.g)}</td><td>${s.n}</td><td>${s.pair.toFixed(2)}</td><td>${s.loo.toFixed(2)}</td><td>${s.rel.toFixed(2)}</td><td>${s.half.toFixed(0)} of ${K}</td></tr>`).join("");
draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
