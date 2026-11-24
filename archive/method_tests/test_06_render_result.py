#!/usr/bin/env python3
"""
Write test_06/test_06_results.html: a local, self-contained page for inspecting test 6
(test_06_prob_attributes.py). Read-only; open it in a browser, nothing is published.

For each attribute set that has results (top 99: step1_*/step3_*, all >= 25 people: step1_all_*/step3_all_*):
  - run metadata per step (calls, time, tokens, failures) and stability
  - scatter: step 1 logit score (x) vs step 3 selection rate (y), one dot per attribute
  - digit bias: step 1 fitted (and content-free) factor per digit; step 3 selection rate per digit
  - step 2 probe table (top 99 only)
  - a sortable, searchable attribute table; click an attribute (or a dot) to see every call it was in:
    step 1 batches with all ten probabilities, step 3 batches with what was picked and the raw reply

    python data/misnomer/version_2/test_06_render_result.py
"""

from __future__ import annotations

import json

import pandas as pd

from common import HERE

T6 = HERE / "test_06"
OUT = T6 / "test_06_results.html"
NOTA = "none of the above"


def jsonl(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def load_set(sfx, label):
    f1, f3 = T6 / f"step1{sfx}_scores.tsv", T6 / f"step3{sfx}_scores.tsv"
    if not f1.exists():
        return None
    s1 = pd.read_csv(f1, sep="\t", index_col="attribute")
    s3 = pd.read_csv(f3, sep="\t", index_col="attribute") if f3.exists() else None
    attrs = list(s1.index)
    aidx = {a: i for i, a in enumerate(attrs)}

    def num(v):
        return None if pd.isna(v) else round(float(v), 4)

    rows = []
    for a in attrs:
        r1 = s1.loc[a]
        r3 = s3.loc[a] if s3 is not None and a in s3.index else None
        rows.append([a, int(r1.n_people), num(r1.score), num(r1.score_half_a), num(r1.score_half_b), num(r1.p_vs_nota),
                     int(r1.wins), int(r1["rank"]),
                     None if r3 is None else num(r3.rate), None if r3 is None else int(r3.picks),
                     None if r3 is None else int(r3.appearances), None if r3 is None else num(r3.rate_half_a),
                     None if r3 is None else num(r3.rate_half_b), None if r3 is None else int(r3["rank"])])

    def enc_calls(recs, step):
        out = []
        for r in recs:
            if not r.get("ok", True) or "options" not in r:
                continue
            opts = [aidx.get(o["option"], -1) if o["option"] != NOTA else -1 for o in r["options"]]
            c = {"s": step, "who": r["person"], "pass": r["pass"], "batch": r["batch"], "o": opts}
            if step == 1:
                c["p"] = [round(o["p"], 5) for o in r["options"]]
                c["mass"] = r.get("label_mass")
            else:
                c["k"] = [1 if o["selected"] else 0 for o in r["options"]]
                c["text"] = r.get("text", "")[:240]
                c["fin"] = r.get("finish_reason")
            out.append(c)
        return out

    m1 = json.loads((T6 / f"step1{sfx}_manifest.json").read_text())
    m3p = T6 / f"step3{sfx}_manifest.json"
    m3 = json.loads(m3p.read_text()) if m3p.exists() else None
    bias = pd.read_csv(T6 / f"step1{sfx}_digit_bias.tsv", sep="\t")
    data = {
        "label": label, "attrs": attrs, "rows": rows,
        "calls": enc_calls(jsonl(T6 / f"step1{sfx}_calls.jsonl"), 1) + (enc_calls(jsonl(T6 / f"step3{sfx}_calls.jsonl"), 3) if m3 else []),
        "meta": {"step 1 (logits)": m1["metadata"], **({"step 3 (generated)": m3["metadata"]} if m3 else {})},
        "stab1": m1["stats"]["stability"], "split1": m1["stats"]["split_half_spearman"],
        "stab3": m3["stats"]["convergence"] if m3 else None, "split3": m3["stats"]["split_half_spearman"] if m3 else None,
        "agree": m3["stats"]["agreement_with_step1"] if m3 else None,
        "nota1": {"p_mean": m1["stats"]["nota_p_mean"], "wins": m1["stats"]["nota_wins"], "cf": m1["stats"]["nota_p_content_free_mean"]},
        "nota3": m3["stats"]["nota_selection_rate"] if m3 else None,
        "picks3": m3["stats"]["picks_per_call"] if m3 else None,
        "bias": {"fitted": bias.fitted_factor.round(3).tolist(),
                 "cf": bias.content_free_factor.round(3).tolist() if "content_free_factor" in bias else None},
        "bias3": [m3["stats"]["selection_rate_by_digit"][str(d)] if str(d) in m3["stats"]["selection_rate_by_digit"]
                  else m3["stats"]["selection_rate_by_digit"].get(d) for d in range(10)] if m3 else None,
        "person": m1["args"]["person"], "model": m1["model"], "passes": m1["args"]["passes"],
        "prompts": {"step 1": {"system": m1["system"], "question": m1["question"], "prefill": m1["prefill"]},
                    **({"step 3": {"system": m3["system"], "question": m3["question"], "prefill": m3["prefill"],
                                   "sampling": m3["sampling"]}} if m3 else {})},
    }
    if sfx == "" and (T6 / "step2_probes.tsv").exists():
        p2 = pd.read_csv(T6 / "step2_probes.tsv", sep="\t")
        m2 = json.loads((T6 / "step2_manifest.json").read_text())
        data["step2"] = {"rows": p2.round(3).values.tolist(), "cols": list(p2.columns),
                         "comp": m2["stats"]["comparison_with_step1"], "meta": m2["metadata"]}
    return data


def main():
    sets = {k: v for k, v in (("top99", load_set("", "Donald J. Trump · top 99")),
                              ("all", load_set("_all", "Donald J. Trump · all ≥25 people"))) if v}
    for f in sorted(T6.glob("step1_final_*_scores.tsv")):  # one set per person on the cleaned list
        sfx = f.name.removeprefix("step1").removesuffix("_scores.tsv")
        d = load_set(sfx, "")
        if d:
            d["label"] = f"{d['person']} · cleaned list"
            sets[sfx.lstrip("_")] = d
    js = json.dumps(sets, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(TEMPLATE.replace("/*__DATA__*/{}", js), encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB; sets: {', '.join(sets)})")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Attribute Probe Results</title>
<style>
:root { color-scheme: light; --bg:#f5f6f8; --surface:#fcfcfb; --fg:#0b0b0b; --muted:#52514e; --faint:#8a8984; --line:#dddcd7;
  --grid:#ebeae6; --series-1:#2a78d6; --series-2:#eb6834; --hl:#eb6834; --ghost:#efeeea; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --bg:#111110; --surface:#1a1a19;
  --fg:#f0efec; --muted:#c3c2b7; --faint:#8d8c85; --line:#33332f; --grid:#2a2a27; --series-1:#3987e5; --series-2:#d95926; --hl:#d95926; --ghost:#242422; } }
:root[data-theme="dark"] { color-scheme: dark; --bg:#111110; --surface:#1a1a19; --fg:#f0efec; --muted:#c3c2b7; --faint:#8d8c85;
  --line:#33332f; --grid:#2a2a27; --series-1:#3987e5; --series-2:#d95926; --hl:#d95926; --ghost:#242422; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.wrap { max-width:1280px; margin:0 auto; padding:18px 16px 60px; display:grid; gap:14px; }
h1 { font-size:19px; margin:0; } h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 8px; }
.meta { color:var(--muted); font-size:12.5px; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:12px 14px; min-width:0; }
.grid2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:14px; }
.chips { display:flex; flex-wrap:wrap; gap:4px; }
.chip { font:12.5px system-ui, sans-serif; border:1px solid var(--line); background:none; color:var(--muted); border-radius:999px; padding:3px 11px; cursor:pointer; }
.chip.on { border-color:var(--series-1); color:var(--fg); background:color-mix(in srgb, var(--series-1) 12%, transparent); }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:8px; }
.tile { border:1px solid var(--line); border-radius:6px; padding:7px 9px; }
.tile .v { font-size:18px; font-weight:600; font-variant-numeric: tabular-nums; }
.tile .k { font-size:11.5px; color:var(--muted); }
table { border-collapse:collapse; font-size:12.5px; width:100%; }
th, td { border-bottom:1px solid var(--line); padding:4px 7px; text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:11.5px; position:sticky; top:0; background:var(--surface); cursor:pointer; white-space:nowrap; }
td.n { text-align:right; font-variant-numeric: tabular-nums; }
tr.sel td { background:color-mix(in srgb, var(--hl) 14%, transparent); }
tbody tr { cursor:pointer; } tbody tr:hover td { background:var(--ghost); }
.scroll { overflow:auto; }
.tablebox { max-height:520px; overflow:auto; }
input[type=search] { font:13px system-ui, sans-serif; padding:6px 9px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); width:260px; max-width:100%; }
svg text { fill:var(--muted); font:11px system-ui, sans-serif; }
.tip { position:fixed; pointer-events:none; background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:6px 8px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.15); display:none; z-index:10; max-width:280px; }
.legend { display:flex; gap:14px; font-size:12px; color:var(--muted); margin:2px 0 6px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
.batch { border:1px solid var(--line); border-radius:6px; padding:6px 8px; margin:0 0 8px; }
.batch .hd { font-size:11.5px; color:var(--muted); margin-bottom:3px; }
.opt { display:grid; grid-template-columns: 16px minmax(120px, 210px) 1fr 54px; gap:6px; align-items:center; font-size:12px; line-height:18px; }
.opt.me { font-weight:600; }
.opt.me .nm { color:var(--fg); background:color-mix(in srgb, var(--hl) 20%, transparent); border-radius:3px; padding:0 3px; }
.opt.nota .nm { font-style:italic; color:var(--muted); }
.bar { height:8px; background:var(--series-1); border-radius:0 4px 4px 0; min-width:1px; }
.pk { font-size:12px; }
.raw { font:11.5px ui-monospace, Menlo, monospace; color:var(--muted); margin-top:3px; overflow-wrap:anywhere; }
.cols2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap:14px; }
pre { white-space:pre-wrap; font:11.5px ui-monospace, Menlo, monospace; color:var(--muted); margin:4px 0 0; }
details summary { cursor:pointer; color:var(--muted); font-size:12.5px; }
</style></head><body>
<div class="wrap">
  <div><h1>Attribute probe results <span class="meta" id="who"></span></h1>
  <div class="meta">Test 6. Step 1: Gemma picks the one option that fits best; probabilities read from logits; score = log-odds vs “none of the above”, digit bias removed. Step 3: same batches, Gemma lists every option that applies; rate = picks / appearances.</div></div>
  <div class="card"><div class="chips" id="sets"></div></div>
  <div class="card"><h2>Run metadata</h2><div id="metaTiles"></div></div>
  <div class="grid2">
    <div class="card"><h2>Stability and agreement</h2><div id="stab"></div></div>
    <div class="card"><h2>Step 1 score vs step 3 rate (one dot per attribute)</h2><div id="scatter"></div><div class="meta">Hover for values; click a dot to open the attribute below.</div></div>
  </div>
  <div class="grid2">
    <div class="card"><h2>Step 1 digit bias (factor on probability, 1 = none)</h2><div id="bias1"></div></div>
    <div class="card"><h2>Step 3 selection rate by digit (last option = 9)</h2><div id="bias3"></div></div>
  </div>
  <div class="card" id="s2card"><h2>Step 2: probes from step 1 among weaker fillers</h2><div id="step2"></div></div>
  <div class="card"><h2>Attributes</h2>
    <div style="display:flex; gap:10px; align-items:center; margin-bottom:8px; flex-wrap:wrap"><input type="search" id="q" placeholder="Search attributes"><span class="meta" id="acount"></span></div>
    <div class="tablebox" id="atable"></div></div>
  <div class="card" id="detail"><h2>Attribute detail</h2><div class="meta">Click an attribute in the table or a dot in the scatter.</div></div>
  <div class="card"><details><summary>Prompts and settings</summary><div id="prompts"></div></details></div>
</div>
<div class="tip" id="tip"></div>
<script>
const SETS = /*__DATA__*/{};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f = (v, d=2) => v === null || v === undefined ? "–" : (+v).toFixed(d);
const tip = document.getElementById("tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; const x = Math.min(e.clientX + 14, innerWidth - 290); tip.style.left = x + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip() { tip.style.display = "none"; }
let S = null, key = Object.keys(SETS)[0], sel = null, sortCol = 2, sortDir = -1;
const COLS = [["attribute",0,"s"],["people",1,"n"],["s1 score",2,"n"],["s1 half A",3,"n"],["s1 half B",4,"n"],["p vs NOTA",5,"n"],["s1 wins",6,"n"],["s1 rank",7,"n"],
              ["s3 rate",8,"n"],["s3 picks",9,"n"],["s3 half A",11,"n"],["s3 half B",12,"n"],["s3 rank",13,"n"]];

function drawSets() {
  const el = document.getElementById("sets"); el.innerHTML = "";
  for (const k of Object.keys(SETS)) {
    const b = document.createElement("button"); b.className = "chip" + (k === key ? " on" : "");
    b.textContent = `${SETS[k].label} (${SETS[k].attrs.length} attributes)`; b.onclick = () => { key = k; sel = null; render(); }; el.appendChild(b);
  }
}
function tiles() {
  let h = "";
  for (const [step, m] of Object.entries(S.meta)) {
    const t = [["wall time", m.wall_seconds + " s"], ["calls", m.calls], ["s / call", m.seconds_per_call_mean],
      ["prompt tokens", (m.prompt_tokens_total||0).toLocaleString()], ["output tokens", (m.completion_tokens_total||0).toLocaleString()],
      ["failed calls", m.failed_calls_no_logprobs ?? 0]];
    if (m.label_mass_min !== undefined) t.push(["label mass min / median", m.label_mass_min + " / " + m.label_mass_median]);
    if (m.calls_with_trailing_text !== undefined) t.push(["replies with trailing text", m.calls_with_trailing_text]);
    if (m.finish_reasons) t.push(["hit token cap", m.finish_reasons.length || 0]);
    if (m.calls_content_free) t.push(["of which content-free", m.calls_content_free]);
    h += `<div class="meta" style="margin:4px 0">${esc(step)} · started ${esc(m.started_utc)}</div><div class="tiles">` +
         t.map(([k, v]) => `<div class="tile"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`).join("") + "</div>";
  }
  document.getElementById("metaTiles").innerHTML = h;
}
function stab() {
  const row = (name, st, split) => !st ? "" : Object.entries(st).map(([k, v]) => `<tr><td>${name}</td><td>${k.replace(/_/g, " ")}</td><td class="n">${v.spearman_mean}</td><td class="n">${v.spearman_min}</td><td class="n">${v.top10_overlap_mean}</td></tr>`).join("")
    + `<tr><td>${name}</td><td>first vs second half</td><td class="n">${split}</td><td></td><td></td></tr>`;
  let h = `<table><thead><tr><th>step</th><th>split</th><th>spearman</th><th>min</th><th>top-10 overlap</th></tr></thead><tbody>${row("step 1", S.stab1, S.split1)}${row("step 3", S.stab3, S.split3)}</tbody></table>`;
  if (S.agree) h += `<div style="margin-top:10px" class="meta">Step 3 vs step 1: spearman(rate, score) <b>${S.agree.spearman_rate_vs_step1_score}</b> · pearson(logit rate, score) ${S.agree.pearson_rate_logit_vs_step1_score} · pearson(rate, p vs NOTA) ${S.agree.pearson_rate_vs_step1_p_vs_nota} · top-10 overlap ${S.agree.top10_overlap}/10</div>`;
  h += `<div class="meta" style="margin-top:6px">NOTA, step 1: mean P ${S.nota1.p_mean}, won ${S.nota1.wins} calls${S.nota1.cf !== null ? `; content-free name “N/A”: mean P ${S.nota1.cf}` : ""}${S.nota3 !== null ? ` · step 3: picked in ${(100*S.nota3).toFixed(1)}% of calls, mean ${S.picks3.mean} digits per reply` : ""}</div>`;
  document.getElementById("stab").innerHTML = h;
}
function axisTicks(lo, hi, n) { const step = (hi - lo) / n; return Array.from({length: n + 1}, (_, i) => lo + i * step); }
function scatter() {
  const el = document.getElementById("scatter");
  const pts = S.rows.filter(r => r[8] !== null);
  if (!pts.length) { el.innerHTML = "<div class='meta'>No step 3 results for this set.</div>"; return; }
  const W = 560, H = 330, m = {l: 44, r: 12, t: 10, b: 34};
  const xs = pts.map(r => r[2]); const xlo = Math.floor(Math.min(...xs)), xhi = Math.ceil(Math.max(...xs));
  const X = v => m.l + (v - xlo) / (xhi - xlo) * (W - m.l - m.r), Y = v => H - m.b - v * (H - m.t - m.b);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px">`;
  for (const t of [0, .25, .5, .75, 1]) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${t}</text>`;
  for (let t = xlo; t <= xhi; t++) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--grid)"/><text x="${X(t)}" y="${H - m.b + 15}" text-anchor="middle">${t}</text>`;
  s += `<line x1="${X(0)}" x2="${X(0)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--faint)" stroke-dasharray="3 3"/>`;
  s += `<text x="${(W + m.l) / 2}" y="${H - 4}" text-anchor="middle">step 1 score (log-odds vs NOTA)</text><text transform="translate(11 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">step 3 rate</text>`;
  pts.forEach(r => {
    const i = S.attrs.indexOf(r[0]), on = sel === i;
    s += `<circle data-i="${i}" cx="${X(r[2]).toFixed(1)}" cy="${Y(r[8]).toFixed(1)}" r="${on ? 6 : 4}" fill="${on ? "var(--hl)" : "var(--series-1)"}" fill-opacity="${on ? 1 : .55}" stroke="var(--surface)" stroke-width="1.5"/>`;
  });
  el.innerHTML = s + "</svg>";
  el.querySelectorAll("circle").forEach(c => {
    const r = S.rows[+c.dataset.i];
    c.onmousemove = e => showTip(e, `<b>${esc(r[0])}</b><br>step 1 score ${f(r[2])} (rank ${r[7]})<br>step 3 rate ${f(r[8])} (${r[9]}/${r[10]})<br>${r[1]} people`);
    c.onmouseleave = hideTip; c.onclick = () => select(+c.dataset.i);
  });
}
function bars(elId, series, fmt, ref) {   // series: [{name, color, vals}]
  const el = document.getElementById(elId);
  const W = 520, H = 200, m = {l: 40, r: 10, t: 8, b: 26}, n = 10, k = series.length;
  const max = Math.max(...series.flatMap(s => s.vals.filter(v => v !== null))) * 1.1;
  const gw = (W - m.l - m.r) / n, bw = Math.min(22, (gw - 8) / k);
  const Y = v => H - m.b - v / max * (H - m.t - m.b);
  let s = "";
  if (k > 1) s += `<div class="legend">${series.map(x => `<span><i style="background:${x.color}"></i>${esc(x.name)}</span>`).join("")}</div>`;
  s += `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px">`;
  for (const t of axisTicks(0, max, 4)) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${fmt(t)}</text>`;
  if (ref !== undefined) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="var(--faint)" stroke-dasharray="3 3"/>`;
  for (let d = 0; d < n; d++) {
    series.forEach((x, j) => {
      const v = x.vals[d]; if (v === null || v === undefined) return;
      const bx = m.l + d * gw + (gw - k * bw - (k - 1) * 2) / 2 + j * (bw + 2), y = Y(v);
      s += `<path d="M${bx},${H - m.b} V${y + 4} q0,-4 4,-4 h${bw - 8} q4,0 4,4 V${H - m.b} Z" fill="${x.color}" data-t="${esc(x.name)}: digit ${d} = ${fmt(v)}"/>`;
      s += `<rect x="${bx - 1}" y="${m.t}" width="${bw + 2}" height="${H - m.t - m.b}" fill="transparent" data-t="${esc(x.name)}: digit ${d} = ${fmt(v)}"/>`;
    });
    s += `<text x="${m.l + d * gw + gw / 2}" y="${H - m.b + 15}" text-anchor="middle">${d}</text>`;
  }
  el.innerHTML = s + "</svg>";
  el.querySelectorAll("[data-t]").forEach(b => { b.onmousemove = e => showTip(e, esc(b.dataset.t)); b.onmouseleave = hideTip; });
}
function biasCharts() {
  const ser = [{name: "fitted on " + S.person, color: "var(--series-1)", vals: S.bias.fitted}];
  if (S.bias.cf) ser.push({name: "content-free “N/A”", color: "var(--series-2)", vals: S.bias.cf});
  bars("bias1", ser, v => "×" + v.toFixed(1), 1);
  if (S.bias3) bars("bias3", [{name: "selection rate", color: "var(--series-1)", vals: S.bias3}], v => v.toFixed(2));
  else document.getElementById("bias3").innerHTML = "<div class='meta'>No step 3 results for this set.</div>";
}
function step2() {
  const card = document.getElementById("s2card");
  if (!S.step2) { card.style.display = "none"; return; }
  card.style.display = "";
  const c = S.step2.cols, cm = S.step2.comp;
  let h = `<div class="scroll"><table><thead><tr>${c.map(x => `<th>${esc(x.replace(/_/g, " "))}</th>`).join("")}</tr></thead><tbody>` +
    S.step2.rows.map(r => `<tr data-a="${esc(r[0])}">${r.map((v, i) => `<td class="${i ? "n" : ""}">${i ? (Number.isInteger(v) ? v : f(v)) : esc(v)}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>";
  h += `<div class="meta" style="margin-top:6px">pearson ${cm.pearson_step1_vs_step2}, spearman ${cm.spearman_step1_vs_step2}, mean shift ${cm.mean_shift}, mean |shift| ${cm.mean_abs_shift} vs step 1's own half-to-half gap ${cm.step1_mean_abs_half_gap_for_probes} · ${S.step2.meta.calls} calls, ${S.step2.meta.wall_seconds} s</div>`;
  document.getElementById("step2").innerHTML = h;
  document.querySelectorAll("#step2 tr[data-a]").forEach(tr => tr.onclick = () => { const i = S.attrs.indexOf(tr.dataset.a); if (i >= 0) select(i); });
}
function table() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const rows = S.rows.map((r, i) => [r, i]).filter(([r]) => !q || r[0].toLowerCase().includes(q));
  const [, ci, kind] = COLS[sortCol];
  rows.sort((a, b) => { const x = a[0][ci], y = b[0][ci]; if (x === null) return 1; if (y === null) return -1; return (kind === "s" ? String(x).localeCompare(y) : x - y) * sortDir; });
  document.getElementById("acount").textContent = `${rows.length} of ${S.rows.length}`;
  let h = `<table><thead><tr>${COLS.map(([n], j) => `<th data-j="${j}">${n}${j === sortCol ? (sortDir < 0 ? " ▾" : " ▴") : ""}</th>`).join("")}</tr></thead><tbody>`;
  h += rows.map(([r, i]) => `<tr data-i="${i}" class="${sel === i ? "sel" : ""}">${COLS.map(([, c, k]) => `<td class="${k === "n" ? "n" : ""}">${k === "s" ? esc(r[c]) : (c === 1 || c === 6 || c === 7 || c === 9 || c === 13 ? (r[c] ?? "–") : f(r[c]))}</td>`).join("")}</tr>`).join("");
  const el = document.getElementById("atable"); el.innerHTML = h + "</tbody></table>";
  el.querySelectorAll("th").forEach(th => th.onclick = () => { const j = +th.dataset.j; sortDir = j === sortCol ? -sortDir : (COLS[j][2] === "s" ? 1 : -1); sortCol = j; table(); });
  el.querySelectorAll("tbody tr").forEach(tr => tr.onclick = () => select(+tr.dataset.i));
}
function batchHtml(c, me) {
  const label = c.who === S.person ? "" : ` · <b>${esc(c.who)}</b> (content-free check)`;
  let h = `<div class="batch"><div class="hd">step ${c.s} · pass ${c.pass} · batch ${c.batch}${label}${c.s === 1 && c.mass ? ` · label mass ${c.mass}` : ""}${c.s === 3 && c.fin === "length" ? " · hit token cap" : ""}</div>`;
  c.o.forEach((a, d) => {
    const name = a < 0 ? "none of the above" : S.attrs[a], cls = (a === me ? " me" : "") + (a < 0 ? " nota" : "");
    if (c.s === 1) h += `<div class="opt${cls}"><span>${d}</span><span class="nm">${esc(name)}</span><span><div class="bar" style="width:${(100 * c.p[d]).toFixed(1)}%"></div></span><span class="n" style="text-align:right">${(100 * c.p[d]).toFixed(1)}%</span></div>`;
    else h += `<div class="opt${cls}"><span>${d}</span><span class="nm">${esc(name)}</span><span class="pk">${c.k[d] ? "✓ picked" : ""}</span><span></span></div>`;
  });
  if (c.s === 3) h += `<div class="raw">reply: ${esc(c.text)}</div>`;
  return h + "</div>";
}
function select(i) {
  sel = i; scatter(); table();
  const r = S.rows[i], cs = S.calls.filter(c => c.o.includes(i));
  const c1 = cs.filter(c => c.s === 1 && c.who === S.person), cf = cs.filter(c => c.s === 1 && c.who !== S.person), c3 = cs.filter(c => c.s === 3);
  let h = `<h2>Attribute detail</h2><div style="font-size:17px;font-weight:600">${esc(r[0])}</div>
    <div class="meta">${r[1]} people in the mining run · step 1 score ${f(r[2])} (halves ${f(r[3])} / ${f(r[4])}), rank ${r[7]}, p vs NOTA ${f(r[5], 3)}, won ${r[6]} batches
    ${r[8] !== null ? ` · step 3 rate ${f(r[8])} (${r[9]}/${r[10]} picked; halves ${f(r[11])} / ${f(r[12])}), rank ${r[13]}` : ""}</div>
    <div class="cols2" style="margin-top:10px"><div><h2>Step 1 batches (${c1.length})</h2>${c1.map(c => batchHtml(c, i)).join("")}
    ${cf.length ? `<details><summary>content-free “N/A” batches (${cf.length})</summary>${cf.map(c => batchHtml(c, i)).join("")}</details>` : ""}</div>
    <div><h2>Step 3 batches (${c3.length})</h2>${c3.map(c => batchHtml(c, i)).join("") || "<div class='meta'>none</div>"}</div></div>`;
  const el = document.getElementById("detail"); el.innerHTML = h;
  el.scrollIntoView({behavior: "smooth", block: "start"});
}
function prompts() {
  document.getElementById("prompts").innerHTML = Object.entries(S.prompts).map(([k, v]) => `<div style="margin-top:8px"><b>${esc(k)}</b><pre>${esc(JSON.stringify(v, null, 2))}</pre></div>`).join("");
}
function render() {
  S = SETS[key];
  document.getElementById("who").textContent = `· ${S.person} · ${S.model} · ${S.passes} passes`;
  drawSets(); tiles(); stab(); scatter(); biasCharts(); step2(); table(); prompts();
  document.getElementById("detail").innerHTML = `<h2>Attribute detail</h2><div class="meta">Click an attribute in the table or a dot in the scatter.</div>`;
}
document.getElementById("q").oninput = table;
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
