#!/usr/bin/env python3
"""
Write sample_browser.html for one 02_sample_names.py run: a self-contained page (no network) to inspect
who was sampled. 02_sample_names.py calls this at the end; it can also be run by hand on a run folder.

Left: every target, filterable by field and split, searchable, with rank and views.
Right: the selected target's ladder. Rows = the target, then each bucket below it (real namesakes),
then the semi-nulls; columns = first-name axis and surname axis. Empty slots show as gaps with the
number of candidates (0 = nobody of that name in that bucket). Below: the competition names the
target gives its first name or surname to. A second tab lists the null names on the 4 x 4 frequency grid.

    .venv/bin/python pipeline/sample_browser.py generated_data/02_sample_names/<run>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from common import BUCKET_NAMES


def _clean(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v.item() if hasattr(v, "item") else v


def build(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    D = pd.read_csv(run_dir / "names.tsv", sep="\t", keep_default_na=False, na_values=[""])
    S = pd.read_csv(run_dir / "entourage_slots.tsv", sep="\t", keep_default_na=False, na_values=[""])
    rep = lambda df, cols: [{c: _clean(r[c]) for c in cols} for r in df[cols].to_dict("records")]

    T = D[D.group == "target"].sort_values(["field", "rank_en"])
    data = {
        "run": run_dir.name,
        "buckets": {str(k): v for k, v in BUCKET_NAMES.items()},
        "sizes": {g: {s: int(n) for s, n in c.items()} for g, c in
                  D.groupby("group")["split"].value_counts().unstack(fill_value=0).iterrows()},
        "targets": rep(T, ["name_id", "anchor_qid", "name", "label", "field", "split", "sex", "rank_en", "field_rank",
                           "views_en", "views_mean_en", "bucket_en", "description_en"]),
        "entourage": rep(D[D.group == "entourage"], ["anchor_qid", "axis", "bucket_en", "name", "label", "rank_en",
                                                     "views_en", "field", "description_en", "other_part_target"]),
        "slots": rep(S, ["anchor_qid", "axis", "bucket_en", "candidates", "drawn"]),
        "semi": rep(D[D.group == "semi_null"], ["anchor_qid", "axis", "name", "first_bin", "last_bin", "replaced", "fame_collision"]),
        "comp": rep(D[D.group == "competition"], ["name", "first_from_qid", "first_from", "last_from_qid",
                                                  "last_from", "field", "split"]),
        "nulls": rep(D[D.group == "null_name"], ["name", "split", "sex", "first_bin", "last_bin",
                                                 "first_best_bucket", "last_best_bucket", "fame_collision"]),
    }
    out = run_dir / "sample_browser.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sampled names</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1c1e;--mut:#6b6b70;--line:#e3e3e0;--card:#fff;--acc:#d1495b;--ent:#c98a1a;--semi:#00a19a;--comp:#8e5bd1;--null:#30638e;--gap:#f1f1ee;--fc:#e8590c}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececec;--mut:#9a9aa0;--line:#2e2e32;--card:#1f1f22;--gap:#26262a}}
*{box-sizing:border-box}.fc{font-size:11px;padding:0 5px;border-radius:4px;background:var(--fc);color:#fff}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
h1{font-size:16px;margin:0}.mut{color:var(--mut)}.tabs button{border:1px solid var(--line);background:var(--card);color:var(--fg);padding:4px 10px;border-radius:6px;cursor:pointer}
.tabs button.on{border-color:var(--fg)}table.sz{border-collapse:collapse;font-variant-numeric:tabular-nums}table.sz td,table.sz th{padding:1px 8px;text-align:right}table.sz th:first-child,table.sz td:first-child{text-align:left}
main{display:grid;grid-template-columns:360px 1fr;height:calc(100vh - 64px)}
#left{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
.ctl{padding:10px;display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--line)}
.ctl input,.ctl select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
#list{overflow:auto;flex:1}.t{padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer}.t:hover{background:var(--gap)}.t.on{background:var(--gap);box-shadow:inset 3px 0 var(--acc)}
.t small{color:var(--mut)}#right{overflow:auto;padding:16px 20px}
.lad{display:grid;grid-template-columns:110px 1fr 1fr;gap:6px;margin-top:10px}.lad .h{font-weight:600;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.cell{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--c,var(--line));border-radius:6px;padding:6px 8px;min-height:42px}
.cell.gap{background:var(--gap);border-style:dashed;color:var(--mut)}.cell .d{color:var(--mut);font-size:12px}
.row-l{font-size:12px;color:var(--mut);padding-top:8px}.flag{font-size:11px;color:var(--comp)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}.chip{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--c);border-radius:6px;padding:3px 8px;font-size:13px}
h2{font-size:15px;margin:22px 0 4px}.grid{border-collapse:collapse;margin-top:8px}.grid td,.grid th{border:1px solid var(--line);padding:6px;vertical-align:top;font-size:12px}
</style></head><body>
<header><h1>Sampled names</h1><span class="mut" id="run"></span><span class="tabs"><button id="b1" class="on">Targets</button> <button id="b2">Null names</button></span><table class="sz" id="sizes"></table></header>
<main id="m1"><section id="left"><div class="ctl"><input id="q" placeholder="search" size="12"><select id="ff"></select><select id="fs"><option value="">both splits</option><option>test</option><option>dev</option></select><span class="mut" id="n"></span></div><div id="list"></div></section><section id="right"></section></main>
<main id="m2" style="display:none;grid-template-columns:1fr"><section id="right2" style="overflow:auto;padding:16px 20px"></section></main>
<script>
const D=__DATA__;const $=id=>document.getElementById(id);const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=v=>v==null?"":Math.round(v).toLocaleString();$("run").textContent=D.run;
const G=["target","entourage","semi_null","null_name","competition"];let h="<tr><th></th><th>test</th><th>dev</th><th>total</th></tr>";
for(const g of G){const s=D.sizes[g]||{};h+=`<tr><td>${g}</td><td>${fmt(s.test||0)}</td><td>${fmt(s.dev||0)}</td><td>${fmt((s.test||0)+(s.dev||0))}</td></tr>`}$("sizes").innerHTML=h;
const by=(a,k)=>a.reduce((m,r)=>((m[r[k]]??=[]).push(r),m),{});const E=by(D.entourage,"anchor_qid"),SL=by(D.slots,"anchor_qid"),SN=by(D.semi,"anchor_qid");
const CF=by(D.comp,"first_from_qid"),CL=by(D.comp,"last_from_qid");
const fields=[...new Set(D.targets.map(t=>t.field))];$("ff").innerHTML='<option value="">all fields</option>'+fields.map(f=>`<option>${f}</option>`).join("");
let cur=null;
function list(){const q=$("q").value.toLowerCase(),f=$("ff").value,s=$("fs").value;
 const ts=D.targets.filter(t=>(!f||t.field==f)&&(!s||t.split==s)&&(!q||(t.label+" "+t.name).toLowerCase().includes(q)));
 $("n").textContent=ts.length+" targets";
 $("list").innerHTML=ts.map(t=>`<div class="t${t.anchor_qid==cur?" on":""}" data-q="${t.anchor_qid}"><b>${esc(t.label)}</b> <small>${t.field} #${t.field_rank} · ${t.split}</small><br><small>rank ${fmt(t.rank_en)} · ${fmt(t.views_en)} views/mo (mean ${fmt(t.views_mean_en)})</small></div>`).join("");
 for(const el of document.querySelectorAll(".t"))el.onclick=()=>{cur=el.dataset.q;list();show()};}
function person(r,c){return `<div class="cell" style="--c:var(${c})"><b>${esc(r.name)}</b>${r.label&&r.label!=r.name?` <span class="d">(${esc(r.label)})</span>`:""}<div class="d">rank ${fmt(r.rank_en)} · ${fmt(r.views_en)}/mo · ${esc(r.field)}</div><div class="d">${esc(r.description_en)}</div>${r.other_part_target?'<div class="flag">other part belongs to another target</div>':""}</div>`}
function show(){const t=D.targets.find(x=>x.anchor_qid==cur);if(!t){$("right").innerHTML='<p class="mut">Pick a target on the left.</p>';return}
 const e=E[cur]||[],sl=SL[cur]||[],sn=SN[cur]||[];
 let h=`<h2 style="margin-top:0">${esc(t.label)} <span class="mut">— ${esc(t.name)} · ${t.field} #${t.field_rank} · ${t.split} · ${t.sex||"?"}</span></h2><div class="mut">${esc(t.description_en)} · rank ${fmt(t.rank_en)} · ${fmt(t.views_en)} views/mo median, ${fmt(t.views_mean_en)} mean · ${D.buckets[t.bucket_en]}</div>`;
 h+=`<div class="lad"><div></div><div class="h">shares first name “${esc(t.name.split(" ")[0])}”</div><div class="h">shares surname “${esc(t.name.split(" ").slice(1).join(" "))}”</div>`;
 h+=`<div class="row-l">target</div><div class="cell" style="--c:var(--acc)"><b>${esc(t.name)}</b></div><div class="cell" style="--c:var(--acc)"><b>${esc(t.name)}</b></div>`;
 for(let b=t.bucket_en+1;b<=6;b++){h+=`<div class="row-l">${D.buckets[b]}</div>`;
  for(const ax of ["first","last"]){const m=e.filter(r=>r.axis==ax&&r.bucket_en==b),s=sl.find(r=>r.axis==ax&&r.bucket_en==b);
   h+=m.length?m.map(r=>person(r,"--ent")).join(""):`<div class="cell gap">gap · ${s?s.candidates:0} candidates</div>`}}
 h+=`<div class="row-l">semi-null</div>`;for(const ax of ["first","last"]){h+=`<div class="cell" style="--c:var(--semi)">`+sn.filter(r=>r.axis==ax).map(r=>`${esc(r.name)} <span class="d">[${r.first_bin||r.last_bin}]${r.replaced?" (replaced)":""}</span>${r.fame_collision?' <span class="fc">B1 '+r.fame_collision+'</span>':""}`).join("<br>")+`</div>`}
 h+=`</div><h2>Competition</h2><div class="mut">first name given to</div><div class="chips">`+(CF[cur]||[]).map(r=>`<span class="chip" style="--c:var(--comp)">${esc(r.name)} <span class="mut">← ${esc(r.last_from)}</span></span>`).join("")+`</div>`;
 h+=`<div class="mut" style="margin-top:8px">surname given to</div><div class="chips">`+(CL[cur]||[]).map(r=>`<span class="chip" style="--c:var(--comp)">${esc(r.name)} <span class="mut">← ${esc(r.first_from)}</span></span>`).join("")+`</div>`;
 $("right").innerHTML=h}
function nulls(){const bins=["1-100","101-1k","1k-10k","10k+"];let h="";for(const sp of ["test","dev"]){
 h+=`<h2>${sp} null names</h2><div class="mut">rows: first-name frequency bin · columns: surname frequency bin · (B = best fame bucket of a real holder of that part)</div><table class="grid"><tr><th></th>${bins.map(b=>`<th>${b}</th>`).join("")}</tr>`;
 for(const a of bins){h+=`<tr><th>${a}</th>`;for(const b of bins){const c=D.nulls.filter(r=>r.split==sp&&r.first_bin==a&&r.last_bin==b);
  h+=`<td>${c.map(r=>`<span style="color:var(--null)">${esc(r.name)}</span> <span class="mut" title="sex · bucket of the most famous real holder of the first name / surname (– = none)">${r.sex} · first B${r.first_best_bucket??"–"} · last B${r.last_best_bucket??"–"}</span>${r.fame_collision?' <span class="fc">B1 '+r.fame_collision+'</span>':""}`).join("<br>")}</td>`}h+="</tr>"}h+="</table>"}$("right2").innerHTML=h}
$("b1").onclick=()=>{$("m1").style.display="grid";$("m2").style.display="none";$("b1").className="on";$("b2").className=""};
$("b2").onclick=()=>{$("m1").style.display="none";$("m2").style.display="grid";$("b2").className="on";$("b1").className="";nulls()};
for(const id of ["q","ff","fs"])$(id).oninput=list;cur=D.targets[0]?.anchor_qid;list();show();
</script></body></html>
"""

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"wrote {build(Path(sys.argv[1]))}")
