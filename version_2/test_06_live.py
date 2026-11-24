#!/usr/bin/env python3
"""
Live test 6 on localhost: type a name, watch its step 1 scores and step 3 selection rates come in.

It runs the real test 6 code (test_06_prob_attributes.py: same prompts, batches, scoring, retries)
on the cleaned attribute list (attributes_final.tsv), and writes the usual step 1 / step 3 files to
test_06/live/ with tag live_<name>_<UTC time>, so every live result is reproducible. While a run
is going, step 1 is refitted on all calls so far about once a second and step 3 rates are
recounted; the page gets these snapshots over server-sent events. One run at a time (test 6
settings are module-wide); further runs wait in a queue.

Comparison profiles: every finished batch person (test_06/profiles/profiles_long*.tsv), the
default profile (their mean), and earlier live runs.

    python data/misnomer/version_2/test_06_live.py            # then open http://127.0.0.1:8766
    python data/misnomer/version_2/test_06_live.py --port 8766 --workers 16

Local only (binds 127.0.0.1). Pause the batch workers first, or both will share LM Studio.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import queue
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TQDM_DISABLE", "1")   # before test 6 imports tqdm
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("t6", HERE / "test_06_prob_attributes.py")
t6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t6)

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

LIVE = HERE / "test_06" / "live"
PROFILES = HERE / "test_06" / "profiles"
ATTRS = list(pd.read_csv(HERE / "attributes_final.tsv", sep="\t", keep_default_na=False)["head"])
CFG = {"workers": 16}


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, name, model, passes, select_mode, retries):
        self.id = uuid.uuid4().hex[:10]
        self.name, self.model, self.passes = name, model, passes
        self.select_mode, self.retries = select_mode, retries
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.tag = f"live_{t6.slug(name)}_{stamp}"
        self.state = "queued"          # queued | step1 | step3 | done | error | cancelled
        self.error = None
        self.recs = {1: [], 3: []}
        self.lock = threading.Lock()
        self.cancel = False
        self.total = passes * -(-len(ATTRS) // 9)
        self.final = None
        self.t0 = None
        self.version = 0

    def on_record(self, step, rec):
        if self.cancel:
            raise Cancelled()
        with self.lock:
            self.recs[step].append(rec)
            self.version += 1

    def snapshot(self):
        with self.lock:
            r1, r3 = list(self.recs[1]), list(self.recs[3])
        out = {"id": self.id, "name": self.name, "tag": self.tag, "model": self.model, "passes": self.passes,
               "state": self.state, "error": self.error, "total": self.total,
               "done1": len(r1), "done3": len(r3), "attrs": ATTRS,
               "elapsed": round(time.time() - self.t0, 1) if self.t0 else 0}
        ok = [r for r in r1 if r["ok"]]
        if ok:
            long = t6.long_table(ok)
            score, _ = t6.fit(long)
            score = score.drop(t6.NOTA)
            out["s1"] = [None if pd.isna(x) else round(float(x), 3) for x in score.reindex(ATTRS)]
            out["nota_p"] = round(float(long[long.option == t6.NOTA].p.mean()), 4)
        if r3:
            rows = [(o["option"], o["selected"]) for r in r3 for o in r["options"] if o["option"] not in (t6.NOTA, t6.CONFIRM)]
            df = pd.DataFrame(rows, columns=["option", "selected"])
            g = df.groupby("option").selected.agg(["sum", "size"])
            rate = (g["sum"] / g["size"]).reindex(ATTRS)
            out["s3"] = [None if pd.isna(x) else round(float(x), 3) for x in rate]
            out["s3_retried"] = sum(1 for r in r3 if r.get("tries", 1) > 1)
            out["s3_broken"] = sum(1 for r in r3 if r.get("final_broken"))
            out["s3_picks"] = round(float(np.mean([len(r["picked"]) for r in r3])), 2)
            nota = [o["selected"] for r in r3 for o in r["options"] if o["option"] == t6.NOTA]
            out["s3_nota_rate"] = round(float(np.mean(nota)), 4) if nota else None
        if self.final:
            out["final"] = self.final
        return out


JOBS: dict[str, Job] = {}
Q: "queue.Queue[Job]" = queue.Queue()


def run_job(job: Job):
    args = argparse.Namespace(step=1, person=job.name, passes=job.passes, set="final", cf_passes=0, seed=1,
                                 model=job.model, workers=CFG["workers"], select_mode=job.select_mode,
                                 retries=job.retries, out_dir=str(LIVE), tag=job.tag)
    t6.configure(args)
    t6.ON_RECORD = job.on_record
    job.t0 = time.time()
    try:
        job.state = "step1"
        t6.step1(args)
        job.state = "step3"
        args.step = 3
        t6.step3(args)
        m1 = json.loads((LIVE / f"step1_final_{job.tag}_manifest.json").read_text())
        s3tag = f"step3_final_{job.tag}" + ("_confirm" if job.select_mode == "confirm" else "")
        m3 = json.loads((LIVE / f"{s3tag}_manifest.json").read_text())
        job.final = {"s1_split_half": m1["stats"]["split_half_spearman"],
                     "s1_top10_overlap": m1["stats"]["split_half_top10_overlap"],
                     "s3_split_half": m3["stats"]["split_half_spearman"],
                     "agree_spearman": m3["stats"]["agreement_with_step1"]["spearman_rate_vs_step1_score"],
                     "top10_overlap_s1_s3": m3["stats"]["agreement_with_step1"]["top10_overlap"],
                     "always_picked": m3["stats"]["attributes_always_picked"],
                     "files": f"test_06/live/step1_final_{job.tag}_* and {s3tag}_*"}
        job.state = "done"
    except Cancelled:
        job.state = "cancelled"
    except Exception as ex:  # shown on the page
        job.state, job.error = "error", repr(ex)
    finally:
        t6.ON_RECORD = None
        with job.lock:
            job.version += 1


def worker():
    while True:
        job = Q.get()
        if job.cancel:
            job.state = "cancelled"
            continue
        run_job(job)


app = FastAPI(title="Test 6 live")


class RunReq(BaseModel):
    name: str
    model: str = t6.MODEL
    passes: int = 20
    select_mode: str = "nota"
    retries: int = 2


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.replace("__ATTRS__", json.dumps(ATTRS))


@app.get("/api/models")
def models():
    try:
        with urllib.request.urlopen(t6.URL + "/models", timeout=5) as r:
            ids = [m["id"] for m in json.load(r)["data"]]
    except Exception:
        ids = []
    gem = [i for i in ids if i.startswith(t6.MODEL)]
    return {"models": gem or [t6.MODEL], "default": t6.MODEL}


@app.post("/api/run")
def run(req: RunReq):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "empty name")
    if req.select_mode not in ("nota", "confirm") or not 2 <= req.passes <= 60:
        raise HTTPException(400, "bad settings")
    job = Job(name, req.model, req.passes, req.select_mode, req.retries)
    JOBS[job.id] = job
    Q.put(job)
    return {"id": job.id, "queued_ahead": Q.qsize() - 1}


@app.post("/api/cancel/{jid}")
def cancel(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404)
    job.cancel = True
    return {"ok": True}


@app.get("/api/jobs")
def jobs():
    return [{"id": j.id, "name": j.name, "state": j.state, "tag": j.tag} for j in JOBS.values()]


@app.get("/api/stream/{jid}")
async def stream(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404)

    async def gen():
        last = -1
        while True:
            if job.version != last:
                last = job.version
                snap = await asyncio.to_thread(job.snapshot)
                yield f"data: {json.dumps(snap)}\n\n"
                if job.state in ("done", "error", "cancelled"):
                    return
            else:
                yield ": keepalive\n\n"
            await asyncio.sleep(1.0)
    return StreamingResponse(gen(), media_type="text/event-stream")


def load_people():
    logs = [pd.read_csv(f, sep="\t", dtype={"qid": str}) for f in sorted(PROFILES.glob("batch_log*.tsv"))]
    if not logs:
        return pd.DataFrame(columns=["qid", "name", "phase"]), pd.DataFrame(), pd.DataFrame()
    log = pd.concat(logs)
    log = log[log.status == "ok"].drop_duplicates("qid", keep="last")
    long = pd.concat([pd.read_csv(f, sep="\t", dtype={"qid": str}) for f in sorted(PROFILES.glob("profiles_long*.tsv"))])
    long = long[long.qid.isin(log.qid)].drop_duplicates(["qid", "attribute"], keep="last")
    s1 = long.pivot(index="qid", columns="attribute", values="s1_score").reindex(columns=ATTRS)
    s3 = long.pivot(index="qid", columns="attribute", values="s3_rate").reindex(columns=ATTRS)
    return log[["qid", "name", "phase"]], s1, s3


PEOPLE = {}


def people_cache():
    if not PEOPLE:
        PEOPLE["log"], PEOPLE["s1"], PEOPLE["s3"] = load_people()
    return PEOPLE


def clean(v):
    return [None if pd.isna(x) else round(float(x), 3) for x in v]


@app.get("/api/people")
def people(reload: bool = False):
    if reload:
        PEOPLE.clear()
    c = people_cache()
    lives = sorted(LIVE.glob("step3_final_live_*_manifest.json"), reverse=True)
    live = [{"q": "live:" + f.name[len("step3_final_"):-len("_manifest.json")].removesuffix("_confirm"),
             "n": json.loads(f.read_text())["args"]["person"] + " (live " + f.name.split("_")[-2] + ")"} for f in lives]
    return {"people": [{"q": "default", "n": "default profile (mean of all finished)"}] + live
            + [{"q": q, "n": f"{n} ({q})"} for q, n in zip(c["log"].qid, c["log"]["name"])]}


@app.get("/api/profile/{q}")
def profile(q: str):
    if q.startswith("live:"):
        tag = q[5:]
        f1 = LIVE / f"step1_final_{tag}_scores.tsv"
        f3 = next(iter(sorted(LIVE.glob(f"step3_final_{tag}*_scores.tsv"))), None)
        if not f1.exists():
            raise HTTPException(404)
        s1 = pd.read_csv(f1, sep="\t", index_col="attribute").score.reindex(ATTRS)
        s3 = pd.read_csv(f3, sep="\t", index_col="attribute").rate.reindex(ATTRS) if f3 else pd.Series(index=ATTRS, dtype=float)
        return {"s1": clean(s1), "s3": clean(s3)}
    c = people_cache()
    if q == "default":
        return {"s1": clean(c["s1"].mean()), "s3": clean(c["s3"].mean())}
    if q not in c["s1"].index:
        raise HTTPException(404)
    return {"s1": clean(c["s1"].loc[q]), "s3": clean(c["s3"].loc[q])}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Test 6 Live</title><style>
:root{--bg:#fbfbf9;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--card:#fff;--acc:#2f5d8a;--pos:#2f7d4f;--neg:#a8432f;--cmp:#b07a1f;--hi:#eef3f8}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e8e7e2;--mut:#9a9992;--line:#2e2e2b;--card:#1e1e1c;--acc:#7fb0de;--pos:#6cc08e;--neg:#e0826d;--cmp:#e0b45c;--hi:#22303d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:8px;flex-wrap:wrap;align-items:center}
h1{font-size:17px;margin:0 12px 0 0}input,select,button{font:inherit;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
button.go{background:var(--acc);color:#fff;border-color:var(--acc);cursor:pointer}button{cursor:pointer}
#name{width:240px}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:160px;display:inline-block;vertical-align:middle}
.bar i{display:block;height:100%;background:var(--acc)}.stat{color:var(--mut);margin-right:14px}.stat b{color:var(--fg)}
.status{padding:8px 16px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:12px 16px}@media (max-width:860px){.cols{grid-template-columns:1fr}}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-width:0}
.panel h2{font-size:15px;margin:0 0 6px}.panel .sub{color:var(--mut);font-size:12px;margin-bottom:6px}
table{border-collapse:collapse;width:100%}td{padding:2px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
td.a{overflow:hidden;text-overflow:ellipsis;max-width:180px}td.n{text-align:right;font-variant-numeric:tabular-nums;width:56px}
td.v{width:45%}.b{display:inline-block;height:9px;border-radius:2px;vertical-align:middle;transition:width .4s}
.cm{color:var(--cmp)}.wide{grid-column:1/-1}svg text{fill:var(--mut);font:11px system-ui,sans-serif}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:12px;display:none;z-index:9}.mut{color:var(--mut)}.err{color:var(--neg)}tr.flash td{background:var(--hi)}
</style></head><body>
<header><h1>Test 6 live</h1>
<input id="name" placeholder="a name, e.g. Donald Hargreave" autofocus>
<select id="model" title="LM Studio instance"></select>
<label class="mut">passes <input id="passes" type="number" value="20" min="2" max="60" style="width:58px"></label>
<select id="mode" title="step 3 layout"><option value="nota">step 3: none of the above</option><option value="confirm">step 3: confirm selection</option></select>
<button class="go" id="go">Run steps 1 + 3</button><button id="stop">Stop</button>
<span class="mut" style="margin-left:auto">view</span><input id="viewq" list="plist" placeholder="a previous run or person" style="width:200px">
<span class="mut">compare with</span><input id="cmpq" list="plist" placeholder="person, default, or live run" style="width:240px"><datalist id="plist"></datalist><button id="cmpx" title="clear comparison">×</button><button id="swap" title="swap which profile is ranked and which is overlaid">⇄ swap</button>
<label class="mut">rows <select id="rows"><option>30</option><option>60</option><option>520</option></select></label>
</header>
<div class="status" style="padding:4px 16px" ><b id="who"></b></div><div class="status" id="status"><span class="mut">Type a name and press Enter. Results stream in as calls finish.</span></div>
<div class="cols">
 <div class="panel"><h2>Step 1 · characteristic</h2><div class="sub">score = log-odds vs "none of the above", refitted on every call so far; positive = picked over NOTA</div><table id="t1"></table></div>
 <div class="panel"><h2>Step 3 · applies</h2><div class="sub">selection rate = picks / appearances so far (sampled at temperature 1)</div><table id="t3"></table></div>
 <div class="panel wide"><h2>Step 1 score vs step 3 rate</h2><div class="sub" id="scsub">one dot per attribute, updating live; gold rings = the comparison profile; hover for names</div><div id="sc"></div></div>
</div><div id="tip"></div>
<script>
const $=id=>document.getElementById(id);const ATTRS=__ATTRS__;let snap=null,cmp=null,es=null,jid=null,prevTop={1:[],3:[]};
fetch("/api/models").then(r=>r.json()).then(d=>{$("model").innerHTML=d.models.map(m=>`<option ${m===d.default?"selected":""}>${m}</option>`).join("")});
let PL=[];const loadPeople=(reload)=>fetch("/api/people"+(reload?"?reload=1":"")).then(r=>r.json()).then(d=>{PL=d.people;$("plist").innerHTML=PL.map(p=>`<option value="${p.n.replace(/"/g,"&quot;")}">`).join("")});loadPeople();
let swapped=false,base=null;
// "view": load a stored profile as the main one, without running anything (a running job keeps going on the server)
function pickView(){const v=$("viewq").value,p=PL.find(x=>x.n===v);if(!p||(base&&base.n===p.n))return;
 fetch("/api/profile/"+encodeURIComponent(p.q)).then(r=>r.json()).then(d=>{if(es){es.close();es=null}snap=null;prevTop={1:[],3:[]};base={...d,n:p.n};
  $("status").innerHTML=`<span><b>${p.n}</b> <span class="mut">stored profile · not running</span></span>`;$("viewq").blur();draw()})}
$("viewq").addEventListener("input",pickView);$("viewq").addEventListener("change",pickView);
$("viewq").addEventListener("focus",()=>{$("viewq").value=""});
$("viewq").addEventListener("blur",()=>{if(!$("viewq").value&&base)$("viewq").value=base.n});
function pickCmp(){const v=$("cmpq").value,p=PL.find(x=>x.n===v);if(!p){if(!v){cmp=null;draw()}return}if(cmp&&cmp.n===p.n)return;
 fetch("/api/profile/"+encodeURIComponent(p.q)).then(r=>r.json()).then(d=>{cmp={...d,n:p.n};$("cmpq").blur();draw()})}
$("cmpq").addEventListener("input",pickCmp);$("cmpq").addEventListener("change",pickCmp);
// datalist only lists options matching the current text: clear it on focus so a new comparator can be chosen
$("cmpq").addEventListener("focus",()=>{$("cmpq").dataset.prev=$("cmpq").value;$("cmpq").value=""});
$("cmpq").addEventListener("blur",()=>{if(!$("cmpq").value&&cmp)$("cmpq").value=cmp.n});
$("cmpx").onclick=()=>{cmp=null;swapped=false;$("cmpq").value="";draw()};
$("swap").onclick=()=>{swapped=!swapped;draw()};
function views(){const L=snap&&(snap.s1||snap.s3)?{s1:snap.s1,s3:snap.s3,n:snap.name+" (live)"}:base;
 let main=L,other=cmp;if((swapped&&cmp)||(!L&&cmp)){main=cmp;other=L}return {main,other}}
$("rows").onchange=()=>draw();
$("name").onkeydown=e=>{if(e.key==="Enter")go()};$("go").onclick=go;
$("stop").onclick=()=>{if(jid)fetch("/api/cancel/"+jid,{method:"POST"})};
function go(){const name=$("name").value.trim();if(!name)return;if(es)es.close();snap=null;base=null;$("viewq").value="";prevTop={1:[],3:[]};draw();
 fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name,model:$("model").value,passes:+$("passes").value,select_mode:$("mode").value})})
 .then(r=>r.json()).then(d=>{jid=d.id;$("status").innerHTML=`<span class="mut">queued${d.queued_ahead>0?` behind ${d.queued_ahead}`:""} …</span>`;
  es=new EventSource("/api/stream/"+jid);es.onmessage=ev=>{snap=JSON.parse(ev.data);draw();if(["done","error","cancelled"].includes(snap.state)){es.close();loadPeople()}}})}
const f=(x,d=2)=>x==null?"–":(+x).toFixed(d);
function drawStatus(){if(!snap)return;const s=snap,p1=s.done1/s.total,p3=s.done3/s.total;
 let h=`<span><b>${s.name}</b> <span class="mut">${s.model} · ${s.passes} passes · ${s.state}${s.error?` <span class="err">${s.error}</span>`:""}</span></span>
 <span class="stat">step 1 <span class="bar"><i style="width:${p1*100}%"></i></span> ${s.done1}/${s.total}</span>
 <span class="stat">step 3 <span class="bar"><i style="width:${p3*100}%"></i></span> ${s.done3}/${s.total}</span>
 <span class="stat">${f(s.elapsed,0)} s</span>`;
 if(s.nota_p!=null)h+=`<span class="stat">NOTA p (s1) <b>${f(s.nota_p,3)}</b></span>`;
 if(s.s3)h+=`<span class="stat">picks/call <b>${s.s3_picks}</b></span><span class="stat">NOTA rate (s3) <b>${f(s.s3_nota_rate,3)}</b></span><span class="stat">retried <b>${s.s3_retried}</b> · still broken <b>${s.s3_broken}</b></span>`;
 if(s.final){const F=s.final;h+=`<span class="stat">split-half s1 <b>${f(F.s1_split_half,3)}</b> · s3 <b>${f(F.s3_split_half,3)}</b></span><span class="stat">agreement s1↔s3 <b>${f(F.agree_spearman,3)}</b></span><span class="stat">always picked <b>${F.always_picked}</b></span><span class="mut">${F.files}</span>`}
 $("status").innerHTML=h}
function drawTable(id,key,step){const el=$(id),V=views();if(!V.main||!V.main[key]){el.innerHTML=`<tr><td class="mut">${snap?"waiting for calls …":""}</td></tr>`;return}
 const A=ATTRS,v=V.main[key],n=+$("rows").value,c=V.other&&V.other[key]?V.other[key]:null,cn=V.other?V.other.n:"";
 const R=A.map((a,i)=>({a,v:v[i],c:c?c[i]:null})).filter(r=>r.v!=null).sort((x,y)=>y.v-x.v).slice(0,n);
 const mx=step===1?Math.max(1e-9,...R.map(r=>Math.abs(r.v)),...(c?R.map(r=>Math.abs(r.c??0)):[])):1;
 const old=new Set(prevTop[step]);prevTop[step]=R.map(r=>r.a);
 el.innerHTML=`<tr class="mut"><td>#</td><td>attribute</td><td class="n">${step===1?"score":"rate"}</td><td></td>${c?`<td class="n cm" title="${cn}">${cn.length>18?cn.slice(0,17)+"…":cn}</td>`:""}</tr>`+
 R.map((r,i)=>{const w=Math.abs(r.v)/mx*100,col=step===1?(r.v>=0?"var(--pos)":"var(--neg)"):"var(--acc)";
  return `<tr class="${old.size&&!old.has(r.a)?"flash":""}"><td class="mut">${i+1}</td><td class="a" title="${r.a}">${r.a}</td><td class="n">${f(r.v)}</td><td class="v"><span class="b" style="width:${w}%;background:${col}"></span>${c&&r.c!=null?`<br><span class="b" style="width:${Math.abs(r.c)/mx*100}%;background:var(--cmp);height:4px"></span>`:""}</td>${c?`<td class="n cm">${f(r.c)}</td>`:""}</tr>`}).join("")}
function spearman(x,y){const n=x.length;if(n<3)return null;const rk=v=>{const o=v.map((x,i)=>[x,i]).sort((a,b)=>a[0]-b[0]),r=Array(n);let i=0;while(i<n){let j=i;while(j+1<n&&o[j+1][0]===o[i][0])j++;for(let k=i;k<=j;k++)r[o[k][1]]=(i+j)/2;i=j+1}return r};
 const a=rk(x),b=rk(y),ma=a.reduce((s,v)=>s+v,0)/n,mb=b.reduce((s,v)=>s+v,0)/n;let sab=0,saa=0,sbb=0;for(let i=0;i<n;i++){sab+=(a[i]-ma)*(b[i]-mb);saa+=(a[i]-ma)**2;sbb+=(b[i]-mb)**2}return sab/Math.sqrt(saa*sbb)}
function drawScatter(){const el=$("sc"),V=views();if(!V.main||!V.main.s1||!V.main.s3){el.innerHTML=`<div class="mut">${snap?"waiting for both steps …":""}</div>`;return}
 const A=ATTRS,M=V.main,O=V.other&&V.other.s1&&V.other.s3?V.other:null,P=A.map((a,i)=>({a,x:M.s1[i],y:M.s3[i]})).filter(p=>p.x!=null&&p.y!=null);
 const C=O?A.map((a,i)=>({a,x:O.s1[i],y:O.s3[i]})).filter(p=>p.x!=null&&p.y!=null):[];
 const xs=[...P,...C].map(p=>p.x),xlo=Math.floor(Math.min(0,...xs)),xhi=Math.ceil(Math.max(1,...xs));
 const W=Math.max(320,el.clientWidth||900),H=360,m={l:44,r:12,t:10,b:34},X=v=>m.l+(v-xlo)/(xhi-xlo)*(W-m.l-m.r),Y=v=>H-m.b-v*(H-m.t-m.b);
 let s=`<svg width="${W}" height="${H}">`;
 for(const t of [0,.25,.5,.75,1])s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--line)"/><text x="${m.l-6}" y="${Y(t)+4}" text-anchor="end">${t}</text>`;
 const st=Math.max(1,Math.round((xhi-xlo)/12));for(let t=xlo;t<=xhi;t+=st)s+=`<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H-m.b}" stroke="var(--line)"/><text x="${X(t)}" y="${H-m.b+15}" text-anchor="middle">${t}</text>`;
 s+=`<line x1="${X(0)}" x2="${X(0)}" y1="${m.t}" y2="${H-m.b}" stroke="var(--mut)" stroke-dasharray="3 3"/><text x="${(W+m.l)/2}" y="${H-4}" text-anchor="middle">step 1 score (log-odds vs NOTA)</text><text transform="translate(11 ${(H-m.b)/2}) rotate(-90)" text-anchor="middle">step 3 rate</text>`;
 C.forEach(p=>s+=`<circle data-n="${p.a} · ${O.n}" data-x="${p.x}" data-y="${p.y}" cx="${X(p.x).toFixed(1)}" cy="${Y(p.y).toFixed(1)}" r="4" fill="none" stroke="var(--cmp)" stroke-opacity=".6"/>`);
 P.forEach(p=>s+=`<circle data-n="${p.a} · ${M.n}" data-x="${p.x}" data-y="${p.y}" cx="${X(p.x).toFixed(1)}" cy="${Y(p.y).toFixed(1)}" r="4" fill="var(--acc)" fill-opacity=".55" stroke="var(--card)" stroke-width="1"/>`);
 el.innerHTML=s+"</svg>";const rho=spearman(P.map(p=>p.x),P.map(p=>p.y)),rc=C.length?spearman(C.map(p=>p.x),C.map(p=>p.y)):null;
 $("scsub").textContent=`blue dots = ${M.n} (Spearman ${rho==null?"–":rho.toFixed(3)} over ${P.length} attributes)`+(O?` · gold rings = ${O.n} (Spearman ${rc==null?"–":rc.toFixed(3)})`:"")+" · hover for names";
 const tip=$("tip");el.querySelectorAll("circle").forEach(c=>{c.onmousemove=e=>{tip.style.display="block";tip.style.left=(e.clientX+12)+"px";tip.style.top=(e.clientY+12)+"px";tip.innerHTML=`<b>${c.dataset.n}</b><br>step 1 ${(+c.dataset.x).toFixed(2)} · step 3 ${(+c.dataset.y).toFixed(2)}`};c.onmouseleave=()=>tip.style.display="none"})}
window.addEventListener("resize",()=>drawScatter());
function draw(){const V=views();$("who").textContent=V.main?`Ranked: ${V.main.n}`+(V.other?` · overlaid (gold): ${V.other.n}`:""):"";drawStatus();drawTable("t1","s1",1);drawTable("t3","s3",3);drawScatter()}
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    CFG["workers"] = a.workers
    LIVE.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
