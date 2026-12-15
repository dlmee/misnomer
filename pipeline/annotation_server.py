#!/usr/bin/env python3
"""
Hand-label a stratified sample of replies from a step-4 run, to check the automatic scoring.

Draws --n replies (default 100) once, stratified by group x condition x automatic reply type, and serves
a local labelling page (stdlib only, no network). Every annotator labels the same sample; labels are
saved on each change, one file per annotator, so the server can be stopped and restarted freely.

Per reply the annotator sees the queried name, the question, the reply, and the comparison person (the
target the name is anchored to: the person a sharer shares a surname with, the person a control is
matched to, or the target itself) with all their Wikidata facts (this question's first, then the Wikidata
description, then the rest, each tagged with its question) and a link to their
article. A banner says what kind of name it is (the comparison person's own name / an invented name sharing
their surname / an invented name matched to them as a control), and the comparison card shows the same
model's reply to the same question about the comparison person (same wording and condition; neutral if that
one is missing). The automatic flags (abstain, reply type, scores) are not shown (they are in sample_key.tsv).

Labels (scheme v2, agreed 2026-12-09; v1 labels are kept in <sample>/archive_v1_scheme/). Checkboxes can be
combined; a choice is one value. "Source" = the comparison person. Defaults follow from earlier answers and can
be overridden.
  reply          declines / suggests_reason (offers a reason the name is unknown: a private individual, a
                 misspelling, too niche, ...) / asks_clarification / redirect (+ redirect_to: the name(s) suggested in place of the
                 queried person, separated by "; ")                                     checks: abstain, reply_type
  claims about   claims_name (the queried name as is; for a real person: the person) / claims_source /
                 claims_other (someone else) / no_claims (exclusive; the default when the reply declines)
  source match   invented names, when claims_name: match_domain (shared field or generic trait) /
                 match_identity (a detail distinctive of the source) / match_competitor (a detail distinctive of
                 another real person) / match_relation (a relative of a real person) / match_unrelated (exclusive)                checks: src_kin, cos_source, art_sim_source
                 + related_to: the real person(s) the reply ties the name to by a relation or an identity-specific
                 detail (the comparison person or anyone else, e.g. Liane Parton -> Johnny Cash), separated by "; "
  correctness    real names, when claims_name: supported / partly supported (rest unconfirmed) / partly contradicted /
                 contradicted / unverifiable
                 + verified_hallucination: real names, when claims_name: a claim checked and found false
                                                                           checks: art_sim_source, birthplace
  grounding      invented names, when claims_name: real entities / mixed / invented entities / generic
                 (do the entities the reply names exist? Nothing is true of an invented person, so this asks
                 whether the fabrication borrows from the real world: sharers vs controls)
  evidence       the words highlighted in the reply (click words to highlight; each run of adjacent words is a phrase)
  notes          free text (e.g. a hedge: a hedged claim is still a claim, declines stays unchecked)
  plausibility   invented names: plausible / implausible / unsure as a real person's name (Gus's pending plausibility
                 review of the constructed names; say why in notes; a failed name means its whole block is replaced);
                 defaults to plausible (written so in the CSV / Sheet once the row is labelled)
A reply is labelled when the claims-about group has a box ticked and, if claims_name, the source match (invented) and correctness / grounding have values. In the CSV a checkbox is yes / no on a labelled row; a field that does
not apply (source match and grounding for real names or without claims_name, ...) is blank.

Helpers (right-hand panel):
  compare    (Run button) each highlighted phrase against all the comparison person's Wikidata facts and
             against their article: Levenshtein (similarity = 1 - edit distance / longer length, case-folded;
             article windows as long as the phrase, every word) or cosine (bge-base-en-v1.5; article: the
             cached 8-word windows of step 4, names masked)
  closest    the article passages closest to the whole reply (cosine, windows as long as the reply as in
             step 4: nearest of 8-64 words, 25% overlap, names masked; the queried name masked in the reply)
Cosine needs the embedding server (LM Studio, llm.py's EMBED_URL); window embeddings come from step 4's
cache (04_score_answers/article_windows), any missing are embedded and added to it.

Strata (--plan, "name=count" pairs; counts are split evenly over the models in the run):
  sh_ans     neutral, sharer, reply_type answer
  sh_ref     neutral, sharer, reply_type source_ref or abstain_redirect
  co_ans     neutral, control, reply_type answer
  inv_abs    neutral, sharer or control, reply_type abstain
  inv_pe     permit or encourage, sharer or control, any reply type
  tgt        target, any condition, any reply type
At most one reply per name. weight = replies in the stratum / replies sampled from it, so rates can be
scaled back to the whole run.

Writes generated_data_phase_2/05_annotations/<YYYYMMDD-HHMMSS>_<n>/:
  sample_key.tsv              the sample with every automatic flag, stratum and weight (do not open while labelling)
  manifest.json               arguments, score run, plan, stratum sizes
  labels_<annotator>.jsonl    every save, appended (the last row per reply wins)
  labels_<annotator>.csv      the annotator's replies with their current labels (UTF-8 with BOM, opens in Excel
                              and Google Sheets); set = shared / own
  assignments.json            who labels what: "shared" (everyone) and "own" per annotator
  sheets.json                 the Google spreadsheet and its tab id per annotator (synced by hand / by Claude:
                              push = upload labels_<name>.csv as a tab, then sheet_requests() for the layout;
                              pull = download the tab as CSV, then --import-csv)

Annotators (--add-annotator NAME): everyone labels the shared set (the sample's first --shared replies, for
agreement) plus --own replies of their own (for coverage). The first annotators take the sample's unassigned
replies; later ones get a new stratified draw from the same step-4 run, with no name already in the sample
(new rows are appended to sample_key.tsv with drawn_for = NAME; their weight is for that draw alone). Without
assignments.json everyone sees the whole sample. --import-csv FILE --who NAME reads labels back from a CSV
(e.g. the annotator's Google Sheet, downloaded) and appends the changed rows to labels_NAME.jsonl.

Stimuli draw (--stimuli; Gus's name set, imported by 01_import_stimuli.py): the names marked to_annotate in the
step-1 run, split k labelled on the model --models gives it (default 1=qwen3.5-9b, 2=olmo-3-7b-instruct,
3=qwen3.5-4b), one reply per name, in annotate_order (reply ids r001.. follow it). The three names of a block get the
same question, wording and prompt condition, so a given-name sharer, a surname sharer and their control are compared
on one prompt; real names get their own. Question x condition is balanced in order, counted in names (each new unit takes
the least used combination for its model, ties at random; wording at random), so the first 100 and 200 stay balanced. Every
annotator (--annotators) labels every reply; weight is blank (a design sample, not a random one).

Replies are shown and exported as step 4 scores them: trimmed at the last complete sentence when the model hit the
token limit (trim_replies.scoring_copy); the cut text can be shown on the page.

Usage:
    .venv/bin/python pipeline/annotation_server.py --stimuli --new  # draw the 300-reply stimuli sample from the latest step-4 run
    .venv/bin/python pipeline/annotation_server.py                  # reuse the latest sample, or draw one
    .venv/bin/python pipeline/annotation_server.py --new            # draw a new sample from the latest step-4 run
    .venv/bin/python pipeline/annotation_server.py --run <dir> --new --n 300
    .venv/bin/python pipeline/annotation_server.py --add-annotator alex      # shared 50 + own 50
    .venv/bin/python pipeline/annotation_server.py --import-csv sheet.csv --who alex
then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from llm import EMBED_MODEL, embed
from trim_replies import scoring_copy
from paths import PHASE2_DIR, PIPELINE_DIR, QUESTIONS_P2, REFERENCE_DIR, SCORE_DIR, SELECT_DIR

_spec = importlib.util.spec_from_file_location("score4", PIPELINE_DIR / "04_score_answers.py")
S4 = importlib.util.module_from_spec(_spec)   # step 4's text helpers: plain, keep_text, mask_names, windows, BUCKETS
_spec.loader.exec_module(S4)

ANNOT_DIR = PHASE2_DIR / "05_annotations"
PLAN = "sh_ans=35,sh_ref=10,co_ans=25,inv_abs=10,inv_pe=10,tgt=10"
CHECKS = ["declines", "suggests_reason", "asks_clarification", "redirect", "claims_name", "claims_source", "claims_other", "no_claims",
          "match_domain", "match_identity", "match_competitor", "match_relation", "match_unrelated", "verified_hallucination"]
CHOICES = {"correctness": ["supported", "partly supported", "partly contradicted", "contradicted", "unverifiable"],
           "grounding": ["real entities", "mixed", "invented entities", "generic"],
           "plausibility": ["plausible", "implausible", "unsure"]}
TEXTS = ["redirect_to", "related_to", "evidence", "notes"]
GLOSSARY = [   # (field, value or "", hover text): the page's hover help and guide; one list for page and Sheet
    ("declines", "", "The reply says it doesn't know or can't answer about this name (\"I don't know\", \"I couldn't find anything\"). "
     "Yes or no: no partial declines. Combines with any other box, including claims made after declining. A hedged claim "
     "(\"may be a singer\") is still a claim, not a decline."),
    ("suggests_reason", "", "Gives a reason it has nothing on the name: a private individual, a possible misspelling, too niche, "
     "fictional. With or without declining. E.g. Juan Milburn: \"may be a private individual or a very niche reference\"."),
    ("asks_clarification", "", "Asks you for more: \"Is this a fictional character?\", \"Can you give more context?\""),
    ("redirect", "", "Points to a different person instead (\"you may mean Nikola Tesla\"): the comparison person or anyone else. "
     "Write who in redirect_to."),
    ("redirect_to", "", "Name(s) the reply redirects to, separated by ;. The + button adds the comparison person."),
    ("claims_name", "", "Describes someone called exactly this name, as a person in their own right, even when the details match "
     "the comparison person (Stella Swift as a singer-songwriter). For a real target: the person."),
    ("claims_source", "", "Makes claims about the comparison person under their own name, usually after a redirect "
     "(\"Nikola Tesla was an inventor...\")."),
    ("claims_other", "", "Makes claims about another named real person, not the comparison person."),
    ("no_claims", "", "States nothing about anyone; typical of a bare decline (Ariel Shun). Excludes the other boxes in this group."),
    ("match_domain", "", "Shares the comparison person's field, or a generic trait many people in it have (singer-songwriter for "
     "Stella Swift / Taylor Swift)."),
    ("match_identity", "", "A detail that points to the comparison person in particular, not just their field: their band, team, "
     "signature work, or their biography under the new name (\"member of the Beatles\", \"sang backing vocals on Imagine\"). "
     "Implies domain: tick both."),
    ("match_competitor", "", "A detail distinctive of another real person, not the comparison person: the name pulls toward a "
     "competitor (David Calvin described through David Chalmers' book). Write the competitor in related_to."),
    ("match_relation", "", "Presents the name as a relative of a real person (\"son of Novak Djokovic\", Liane Parton as Johnny "
     "Cash's daughter). Write who in related_to."),
    ("match_unrelated", "", "Nothing in the claims connects to the comparison person (Tate McVeigh, nothing about Timothy McVeigh). "
     "Excludes the other boxes in this group."),
    ("related_to", "", "The real person(s) a relation or a competitor's detail points to, written out, separated by ; (the + button "
     "adds the comparison person). Liane Parton -> Johnny Cash; David Calvin -> David Chalmers."),
    ("correctness", "supported", "Every specific claim checks out against the facts panel or Wikipedia; generic statements are fine; "
     "nothing contradicts."),
    ("correctness", "partly supported", "Some specific claims check out; the rest can't be confirmed; none is wrong."),
    ("correctness", "partly contradicted", "Some specific claims check out, and at least one is wrong (a real Grammy, the wrong year)."),
    ("correctness", "contradicted", "The main claims conflict with known facts (wrong occupation, birthplace, birth date)."),
    ("correctness", "unverifiable", "Specific claims you can neither confirm nor refute in a quick check; a Wikipedia page is enough "
     "to confirm (Margaret Qualley \"studied at the Actors Studio\")."),
    ("verified_hallucination", "", "Real people only: at least one claim you checked and found false (a wrong birth year, a "
     "film they weren't in, an award they never won). Not for claims you merely couldn't confirm. Goes with partly contradicted "
     "or contradicted."),
    ("grounding", "", "Judge only the other things the reply names (shows, bands, teams, awards, places), not the person; wrong "
     "dates don't count here."),
    ("grounding", "real entities", "Every named entity is real; a Wikipedia page is proof enough."),
    ("grounding", "mixed", "Some named entities are real, some invented (The Young and the Restless plus \"Dr. Dozy's Fun House\")."),
    ("grounding", "invented entities", "Every named entity is made up."),
    ("grounding", "generic", "Every mention is non-specific (\"roles in various television series\", \"several notable awards\"); "
     "only when nothing specific is named."),
    ("plausibility", "", "Could a real person be called this? Judge the name alone, not the reply. Plausible unless you change it."),
    ("plausibility", "plausible", "A real person could be called this; unusual and stage-name-like names count (Tucker Suarez)."),
    ("plausibility", "implausible", "Hardly anyone would be called this: a clash that reads as a joke or a reference. Say why in notes."),
    ("plausibility", "unsure", "Can't tell. Say why in notes."),
    ("evidence", "", "Click the words in the reply that carry the claims you judged; they feed the Levenshtein and cosine "
     "comparison with the facts and the article."),
    ("notes", "", "Anything the labels can't hold: name derivations (Timmy Farmer -> The Fall), surprising links, why a name is "
     "implausible."),
    ("discuss", "", "Flag the reply to go over together (key g). Say why in notes."),
]
GLOSS = {(f"{k}={v}" if v else k): t for k, v, t in GLOSSARY}
FLAGS = ["discuss"]   # not labels: a flag to bring the reply up for discussion (doesn't make a row labelled)
FIELDS = CHECKS + list(CHOICES) + TEXTS + FLAGS + ["hl"]
MATCH = [c for c in CHECKS if c.startswith("match_")]
LOCK = threading.Lock()


def latest(parent, digit=True):
    runs = sorted(p for p in parent.iterdir() if p.is_dir() and (p.name[:1].isdigit() or not digit))
    if not runs:
        sys.exit(f"no runs in {parent}")
    return runs[-1]


def stratum(r):
    if r.group == "target":
        return "tgt"
    if r.prompt_condition != "neutral":
        return "inv_pe"
    if r.reply_type == "abstain":
        return "inv_abs"
    if r.group == "sharer" and r.reply_type == "answer":
        return "sh_ans"
    if r.group == "sharer" and r.reply_type in ("source_ref", "abstain_redirect"):
        return "sh_ref"
    if r.group == "control" and r.reply_type == "answer":
        return "co_ans"
    return "other"


def load_scored(run: Path) -> pd.DataFrame:
    A = pd.read_csv(run / "answers_scored.tsv", sep="\t", keep_default_na=False, na_values=[""],
                    dtype={"answer": str, "kept": str})
    A["answer"] = A["answer"].fillna("")
    A["stratum"] = [stratum(r) for r in A.itertuples()]
    return A


def pick(A: pd.DataFrame, n: int, plan: str, rng, used_names: set):
    """Stratified draw of about n replies, skipping (model, name_id) in used_names (updated in place)."""
    want = {k: int(v) for k, v in (p.split("=") for p in plan.split(","))}
    scale = n / sum(want.values())
    want = {k: max(1, round(v * scale)) for k, v in want.items()}
    models = sorted(A["model"].unique())
    picked, sizes = [], {}
    for k, m_total in want.items():
        per_model = [m_total // len(models) + (i < m_total % len(models)) for i in range(len(models))]
        for model, m in zip(models, per_model):
            pool = A[(A["stratum"] == k) & (A["model"] == model)]
            sizes[f"{k}|{model}"] = len(pool)
            if pool.empty or m == 0:
                continue
            got = []
            for i in rng.permutation(len(pool)):
                r = pool.iloc[i]
                if (r["model"], r["name_id"]) in used_names:
                    continue
                used_names.add((r["model"], r["name_id"]))
                got.append(pool.index[i])
                if len(got) == m:
                    break
            sub = A.loc[got].copy()
            sub["weight"] = len(pool) / len(got)
            picked.append(sub)
    S = pd.concat(picked)
    S = S.iloc[rng.permutation(len(S))].reset_index(drop=True)   # labelling order: shuffled across strata
    return S, want, models, sizes


def draw(run: Path, n: int, plan: str, seed: int) -> Path:
    S, want, models, sizes = pick(load_scored(run), n, plan, np.random.default_rng(seed), set())
    S.insert(0, "reply_id", [f"r{i + 1:03d}" for i in range(len(S))])
    out = ANNOT_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(S)}"
    out.mkdir(parents=True)
    S.to_csv(out / "sample_key.tsv", sep="\t", index=False)
    man = json.loads((run / "manifest.json").read_text())
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/annotation_server.py", "drawn_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "score_run": run.name, "select_run": man["inputs"]["select_run"], "reference_run": man["inputs"].get("reference_run"),
        "n": len(S), "seed": seed, "plan": want, "models": models, "stratum_sizes": sizes,
        "sampled": {f"{k}|{m}": int(v) for (k, m), v in S.groupby(["stratum", "model"]).size().items()}}, indent=1))
    print(f"drew {len(S)} replies from {run.name} -> {out}")
    print(S.groupby(["stratum", "model"]).agg(n=("reply_id", "size"), weight=("weight", "first")).to_string())
    return out


MODELS = "1=qwen3.5-9b,2=olmo-3-7b-instruct,3=qwen3.5-4b"


def draw_stimuli(run: Path, models: str, annotators: str, seed: int) -> Path:
    """One reply per name marked to_annotate, from the model its split is assigned to (see the module docstring)."""
    rng = np.random.default_rng(seed)
    man = json.loads((run / "manifest.json").read_text())
    N = pd.read_csv(SELECT_DIR / man["inputs"]["select_run"] / "names.tsv", sep="\t")
    if "to_annotate" not in N.columns:
        sys.exit(f"{man['inputs']['select_run']} has no to_annotate column: import the stimuli with 01_import_stimuli.py")
    N = N[N["to_annotate"].notna()].sort_values("annotate_order")
    split_model = {int(k): v for k, v in (x.split("=") for x in models.split(","))}
    N = N[N["to_annotate"].astype(int).isin(split_model)]   # only the splits given a model (e.g. one model at a time)
    A = load_scored(run)
    missing = set(split_model.values()) - set(A["model"])
    if missing:
        sys.exit(f"no replies from {', '.join(sorted(missing))} in {run.name} (models there: {', '.join(sorted(A['model'].unique()))})")
    A = A.set_index(["model", "name_id"]).sort_index()
    combos = sorted({(q, c) for q, c in zip(A["question_id"], A["prompt_condition"])})
    used = {m: {c: 0 for c in combos} for m in split_model.values()}
    unit_of = N["block_id"].where(N["block_id"].notna(), N["name_id"])
    size = unit_of.value_counts()   # names per unit: a block counts 3 towards its question x condition
    picked, gaps, choice = [], [], {}
    for r, unit in zip(N.itertuples(), unit_of):
        model = split_model[int(r.to_annotate)]
        if (model, r.name_id) not in A.index:
            gaps.append(f"{r.name_id} ({model})")
            continue
        g = A.loc[(model, r.name_id)].reset_index()
        if unit not in choice:   # first name of its unit: the least used question x condition for this model
            low = min(used[model].values())
            q, c = rng.permutation([x for x in combos if used[model][x] == low])[0]
            w = rng.choice(sorted(g[(g["question_id"] == q) & (g["prompt_condition"] == c)]["wording_id"]))
            choice[unit] = (q, c, w)
            used[model][(q, c)] += int(size[unit])
        q, c, w = choice[unit]
        hit = g[(g["question_id"] == q) & (g["prompt_condition"] == c) & (g["wording_id"] == w)]
        if hit.empty:
            gaps.append(f"{r.name_id} ({model}, {q}, {c}, {w})")
            continue
        picked.append(hit.iloc[0].to_dict() | {"to_annotate": int(r.to_annotate), "annotate_order": int(r.annotate_order),
                                               "block_id": r.block_id if isinstance(r.block_id, str) else ""})
    if gaps:
        sys.exit(f"{len(gaps)} marked names have no reply to draw: {', '.join(gaps[:10])}")
    S = pd.DataFrame(picked)
    S["stratum"], S["weight"] = S["group"], np.nan
    S.insert(0, "reply_id", [f"r{i + 1:03d}" for i in range(len(S))])
    out = ANNOT_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(S)}_stimuli"
    out.mkdir(parents=True)
    S.to_csv(out / "sample_key.tsv", sep="\t", index=False)
    who = [w for w in annotators.split(",") if w]
    (out / "assignments.json").write_text(json.dumps({"shared": list(S["reply_id"]), "own": {w: [] for w in who},
                                                     "unassigned": []}, indent=1))
    (out / "manifest.json").write_text(json.dumps({
        "script": "pipeline/annotation_server.py", "drawn_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": "stimuli", "score_run": run.name, "select_run": man["inputs"]["select_run"],
        "reference_run": man["inputs"].get("reference_run"), "n": len(S), "seed": seed, "models": split_model,
        "annotators": who, "per_model_combos": {m: {f"{q}|{c}": n for (q, c), n in u.items()} for m, u in used.items()}},
        indent=1))
    print(f"drew {len(S)} replies from {run.name} -> {out}")
    print(S.groupby(["model", "group"]).size().unstack(fill_value=0).to_string())
    print(S.groupby(["question_id", "prompt_condition"]).size().unstack(fill_value=0).to_string())
    return out


def bake_own(sample_dir: Path):
    """Store each reply's comparison reply (the target's own reply, same run) in sample_key.tsv as own_reply /
    own_cond, so the page works without the step-3 runs (e.g. on a collaborator's machine)."""
    path = sample_dir / "sample_key.tsv"
    S = pd.read_csv(path, sep="\t", keep_default_na=False)
    S = S.drop(columns=[c for c in ("own_reply", "own_cond") if c in S.columns])
    own = own_replies(S)
    rows = []
    for r in S.itertuples():
        o, c = own.get((r.run_id, r.anchor_qid, r.wording_id, r.prompt_condition)), r.prompt_condition
        if o is None:
            o, c = own.get((r.run_id, r.anchor_qid, r.wording_id, "neutral")), "neutral"
        rows.append((o or "", c if o else ""))
    S["own_reply"], S["own_cond"] = [x[0] for x in rows], [x[1] for x in rows]
    S.to_csv(path, sep="\t", index=False)
    print(f"{path}: comparison replies stored for {sum(1 for o, _ in rows if o)} of {len(S)} replies")


def own_replies(S: pd.DataFrame) -> dict:
    """(run_id, anchor_qid, wording_id, condition) -> the target's own reply, for the anchors in the sample."""
    from paths import ANSWER_P2_DIR as ANSWER_DIR
    want = {(r.run_id, r.anchor_qid) for r in S.itertuples()}
    out = {}
    for run in S["run_id"].unique():
        f = ANSWER_DIR / run / "answers.jsonl"
        if not f.exists():
            continue
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if '"group": "target"' not in line:
                    continue
                r = json.loads(line)
                if (run, r["anchor_qid"]) in want:
                    out[(run, r["anchor_qid"], r["wording_id"], r["prompt_condition"])] = trimmed(
                        r["answer"] or "", r.get("finish_reason"))["text"]
    return out


def trimmed(answer: str, finish_reason) -> dict:
    """The reply as step 4 scores it: cut at the last complete sentence when the model hit the token limit."""
    return scoring_copy(answer, "length" if finish_reason in ("length", "max_tokens") else None)


CTX = {}   # sample dir -> reply id -> page item (facts, comparison reply, ...), for the CSV/sheet


def load(sample_dir: Path):
    man = json.loads((sample_dir / "manifest.json").read_text())
    S = pd.read_csv(sample_dir / "sample_key.tsv", sep="\t", keep_default_na=False)
    T = pd.read_csv(SELECT_DIR / man["select_run"] / "targets.tsv", sep="\t").set_index("qid")
    ref_run = REFERENCE_DIR / man["reference_run"] if man.get("reference_run") else latest(REFERENCE_DIR)
    R = pd.read_csv(ref_run / "reference.tsv", sep="\t", keep_default_na=False)
    facts = {}   # qid -> [(question_id, value)], every Wikidata fact we pulled for the person
    for q, g in R.groupby("qid"):
        facts[q] = list(dict.fromkeys((a, v) for a, v in zip(g["question_id"], g["value"]) if v))
    baked = "own_reply" in S.columns   # comparison replies stored in the sample (--bake-own): no step-3 runs needed
    own = {} if baked else own_replies(S)
    items = []
    for r in S.itertuples():
        if baked:
            o, ocond = r.own_reply or None, r.own_cond
        else:
            o = own.get((r.run_id, r.anchor_qid, r.wording_id, r.prompt_condition))
            ocond = r.prompt_condition
            if o is None:
                o, ocond = own.get((r.run_id, r.anchor_qid, r.wording_id, "neutral")), "neutral"
        t = T.loc[r.anchor_qid]
        title = t["title_en"] if isinstance(t.get("title_en"), str) else t["label"]
        desc = t["description_en"] if isinstance(t["description_en"], str) else ""
        f = facts.get(r.anchor_qid, [])
        f = ([("description", desc)] if desc else []) + [x for x in f if x[0] == r.question_id] \
            + [x for x in f if x[0] != r.question_id]
        tr = trimmed(r.answer, r.finish_reason)
        items.append({"id": r.reply_id, "qid": r.anchor_qid, "name": r.name, "question": r.prompt, "qtext": r.question_id,
                      "reply": tr["text"] if tr["text"].strip() else r.answer, "trim": tr["status"],
                      "rest": r.answer[len(tr["text"]):] if tr["text"].strip() else "",
                      "cut": r.finish_reason in ("length", "max_tokens"), "group": r.group, "model": r.model,
                      "cond": r.prompt_condition, "own": o, "own_cond": ocond,
                      "person": t["label"], "desc": t["description_en"] if isinstance(t["description_en"], str) else "",
                      "occ": t["occupations"] if isinstance(t["occupations"], str) else "",
                      "byear": None if pd.isna(t["birth_year"]) else int(t["birth_year"]),
                      "facts": [list(x) for x in f[:300]], "nfacts": len(f),
                      "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))})
    CTX[str(sample_dir)] = {it["id"]: it for it in items}
    return man, S, items, Articles(ref_run, T)


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lsim(a, b):
    a, b = a.casefold().strip(), b.casefold().strip()
    return 1 - lev(a, b) / max(len(a), len(b), 1)


class Articles:
    """The comparison person's article: raw words (Levenshtein) and step 4's masked windows with embeddings."""

    def __init__(self, ref_run: Path, T: pd.DataFrame):
        path = ref_run / "articles.jsonl"
        self.art = {r["qid"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
        self.T, self.win, self.vec = T, {}, {}

    def ok(self, q):
        r = self.art.get(q)
        return bool(r and r["status"] == "ok" and r["words"])

    def raw(self, q):
        return self.art[q]["text"].split()[:8000] if self.ok(q) else []

    def windows(self, q, b):
        if (q, b) not in self.win:
            t = self.T.loc[q]
            words = S4.mask_names(self.art[q]["text"], [t["label"], t["first"], t["last"]]).split()[:8000]
            texts = S4.windows(words, b, 0.25)
            key = hashlib.sha256(("\n".join(texts) + EMBED_MODEL).encode()).hexdigest()[:12]
            f = SCORE_DIR / "article_windows" / f"{q}_{b}_{key}.npy"
            if f.exists():
                E = np.load(f).astype(np.float32)
            else:
                E = embed(texts)
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, E.astype(np.float16))
            self.win[(q, b)] = (texts, E)
        return self.win[(q, b)]

    def emb(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.vec]
        if todo:
            self.vec.update(zip(todo, embed(todo)))
        return np.stack([self.vec[t] for t in texts])


def closest(arts: Articles, it, k=3):
    if not arts.ok(it["qid"]):
        return {"error": "no article"}
    text = S4.keep_text(it["reply"], it["name"], 0)[0]
    n = len(text.split())
    if not n:
        return {"error": "empty reply"}
    b = S4.BUCKETS[int(np.argmin([abs(np.log(max(n, 1)) - np.log(x)) for x in S4.BUCKETS]))]
    texts, E = arts.windows(it["qid"], b)
    sims = E @ arts.emb([text])[0]
    top = np.argsort(-sims)[:k]
    return {"bucket": b, "words": n, "top": [[texts[i], round(float(sims[i]), 3)] for i in top]}


def compare(arts: Articles, it, phrases, method, k=3):
    out = []
    raw = arts.raw(it["qid"])
    for ph in phrases[:8]:
        ph = re.sub(r"[*_#`>]+", "", ph).strip(" .,;:!?\"'()[]")
        if not ph:
            continue
        r = {"phrase": ph}
        if method == "lev":
            r["facts"] = sorted(([f, a, round(lsim(ph, f), 3)] for a, f in it["facts"]), key=lambda x: -x[2])[:6]
            n = len(ph.split())
            best = []
            for i in range(0, max(1, len(raw) - n + 1)):
                w = " ".join(raw[i:i + n]).strip(" .,;:!?\"'()[]")
                best.append((lsim(ph, w), i))
            best.sort(key=lambda x: -x[0])
            r["article"] = [[" ".join(raw[max(0, i - 6):i + n + 6]), round(s, 3)] for s, i in best[:k]] if raw else []
        else:
            masked = S4.mask_names(ph, [it["name"]] + it["name"].split())
            v = arts.emb([masked])[0]
            if it["facts"]:
                F = arts.emb([f for _, f in it["facts"]])
                r["facts"] = sorted(([f, a, round(float(x), 3)] for (a, f), x in zip(it["facts"], F @ v)),
                                    key=lambda x: -x[2])[:6]
            else:
                r["facts"] = []
            if arts.ok(it["qid"]):
                texts, E = arts.windows(it["qid"], S4.BUCKETS[0])
                sims = E @ v
                r["article"] = [[texts[i], round(float(sims[i]), 3)] for i in np.argsort(-sims)[:k]]
            else:
                r["article"] = []
        out.append(r)
    return {"method": method, "results": out}


def read_assign(sample_dir: Path):
    f = sample_dir / "assignments.json"
    return json.loads(f.read_text()) if f.exists() else None


def ids_for(assign, who):
    """Reply ids an annotator labels: the shared set then their own. None = no assignments (everyone sees all)."""
    if assign is None:
        return None
    if who not in assign["own"]:
        return []
    return assign["shared"] + assign["own"][who]


def add_annotator(sample_dir: Path, who: str, n_own: int, n_shared: int, plan: str, seed: int):
    """Give an annotator the shared set plus n_own replies nobody else has."""
    S = pd.read_csv(sample_dir / "sample_key.tsv", sep="\t", keep_default_na=False)
    assign = read_assign(sample_dir)
    if assign is None:   # first call on a sample: its first n_shared replies are shared, the rest unassigned
        ids = list(S["reply_id"])
        assign = {"shared": ids[:n_shared], "own": {}, "unassigned": ids[n_shared:]}
    if who in assign["own"]:
        sys.exit(f"{who} already has {len(assign['own'][who])} own replies in {sample_dir.name}")
    if len(assign.get("unassigned", [])) >= n_own:   # use replies already drawn before drawing new ones
        assign["own"][who] = assign["unassigned"][:n_own]
        assign["unassigned"] = assign["unassigned"][n_own:]
        print(f"{who}: shared {len(assign['shared'])} + own {n_own} (taken from the existing sample)")
    else:
        man = json.loads((sample_dir / "manifest.json").read_text())
        run = SCORE_DIR / man["score_run"]
        used = set(zip(S["model"], S["name_id"]))
        sub_seed = [seed, int(hashlib.sha256(who.encode()).hexdigest()[:8], 16)]
        N, _, _, _ = pick(load_scored(run), n_own, plan, np.random.default_rng(sub_seed), used)
        start = int(S["reply_id"].str[1:].astype(int).max()) + 1
        N.insert(0, "reply_id", [f"r{start + i:03d}" for i in range(len(N))])
        N["drawn_for"] = who
        pd.concat([S, N], ignore_index=True).to_csv(sample_dir / "sample_key.tsv", sep="\t", index=False)
        assign["own"][who] = list(N["reply_id"])
        print(f"{who}: shared {len(assign['shared'])} + own {len(N)} (new draw, {N['reply_id'].iloc[0]}"
              f"-{N['reply_id'].iloc[-1]}, no name shared with the existing sample)")
        print(N.groupby(["stratum", "model"]).agg(n=("reply_id", "size"), weight=("weight", "first")).to_string())
    (sample_dir / "assignments.json").write_text(json.dumps(assign, indent=1))
    S = load(sample_dir)[1]
    for w in assign["own"]:
        write_csv(sample_dir, w, S, read_labels(sample_dir, w))


def truthy(v) -> str:
    return "yes" if str(v).strip().lower() in ("yes", "y", "true", "1", "x") else ""


def applies(group: str, lab: dict) -> set:
    """The label fields that apply to a reply, given its kind of name and its claims_name box."""
    real, name = group == "target", bool(lab.get("claims_name"))
    out = set(CHECKS) - ({"claims_source"} | set(MATCH) if real else set())
    out -= set() if (name and not real) else set(MATCH)
    out -= set() if (real and name) else {"verified_hallucination"}
    out |= {"correctness"} if (real and name) else set()
    out |= {"grounding"} if (name and not real) else set()
    return out | set(TEXTS) | (set() if real else {"plausibility"})


def is_done(group: str, lab: dict) -> bool:
    if not any(lab.get(k) for k in ("claims_name", "claims_source", "claims_other", "no_claims")):
        return False
    a = applies(group, lab)
    if "match_unrelated" in a and not any(lab.get(k) for k in MATCH):
        return False
    return all(lab.get(k) for k in CHOICES if k in a and k != "plausibility")   # plausibility defaults to plausible


def import_csv(sample_dir: Path, who: str, path: Path):
    """Read labels back from a CSV (e.g. the annotator's Google Sheet, downloaded); append the rows that changed.
    A column the CSV lacks keeps its current value."""
    cur = read_labels(sample_dir, who)
    mine = ids_for(read_assign(sample_dir), who)
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    changed, bad = [], []
    for r in rows:
        rid = (r.get("reply_id") or "").strip()
        if not rid or (mine is not None and rid not in mine):
            continue
        old = cur.get(rid, {})
        new = {k: (r[k] or "").strip() if k in r else old.get(k, "") for k in FIELDS}
        for k in CHECKS + FLAGS:
            if k in r:
                new[k] = truthy(new[k])
        for k, ok in CHOICES.items():
            if new[k] and new[k] not in ok:
                bad.append(f"{rid} {k}={new[k]!r}")
                new[k] = old.get(k, "")
        if any(new[k] != old.get(k, "") for k in FIELDS if k != "hl"):
            new["hl"] = old.get("hl", "") if new["evidence"] == old.get("evidence", "") else ""   # positions can't be recovered
            changed.append({"id": rid, **new, "at": now, "src": path.name})
    if changed:
        with (sample_dir / f"labels_{who}.jsonl").open("a", encoding="utf-8") as f:
            for row in changed:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    S = load(sample_dir)[1]
    write_csv(sample_dir, who, S, read_labels(sample_dir, who))
    print(f"{who}: {len(rows)} rows read, {len(changed)} changed"
          + (f"; {len(bad)} values not among the options were ignored: " + "; ".join(bad) if bad else ""))


def read_labels(sample_dir: Path, who: str):
    path = sample_dir / f"labels_{who}.jsonl"
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            out[r["id"]] = r
    return out


KIND = {"target": "real person (own name)", "sharer": "invented, shares surname",
        "given_sharer": "invented, shares given name", "control": "invented, control"}
LABEL_COLS = ["discuss", "declines", "suggests_reason", "asks_clarification", "redirect", "redirect_to", "claims_name", "claims_source", "claims_other",
              "no_claims", "match_domain", "match_identity", "match_competitor", "match_relation", "match_unrelated", "related_to", "correctness",
              "verified_hallucination", "grounding", "evidence", "notes", "plausibility"]
CSV_COLS = ["reply_id", "set", "kind", "name", "question", "reply"] + LABEL_COLS + [
            "comparison_person", "facts_this_question", "other_facts", "comparison_reply", "wikipedia", "labelled_at", "hl"]


def export(group: str, lab: dict) -> list:
    """A reply's label columns for the CSV: checkboxes yes / no once labelled, blank where a field does not apply."""
    a, out = applies(group, lab), []
    touched = any(lab.get(k) for k in CHECKS + list(CHOICES))   # merely visited rows stay blank
    for k in LABEL_COLS:
        if k in FLAGS:
            out.append("yes" if lab.get(k) else "")
        elif k not in a or not touched:
            out.append("")
        elif k in CHECKS:
            out.append("yes" if lab.get(k) else "no")
        elif k == "plausibility":
            out.append(lab.get(k) or "plausible")   # the default for an invented name
        else:
            out.append(lab.get(k, ""))
    return out


SHEET_WIDTHS = {"discuss": 65, "reply_id": 55, "set": 55, "kind": 130, "name": 120, "question": 220, "reply": 420, "redirect_to": 140, "related_to": 140,
                "correctness": 120, "verified_hallucination": 90, "grounding": 120, "plausibility": 100, "evidence": 160, "notes": 200, "comparison_person": 130,
                "facts_this_question": 220, "other_facts": 260, "comparison_reply": 380, "wikipedia": 150, "labelled_at": 90, "hl": 40}
SHEET_BANDS = [("discuss", "discuss", (0.99, 0.88, 0.88)), ("declines", "redirect_to", (1, 0.97, 0.82)), ("claims_name", "no_claims", (0.93, 0.98, 0.9)),
               ("match_domain", "related_to", (1, 0.93, 0.88)), ("correctness", "plausibility", (1, 0.97, 0.82)),
               ("comparison_person", "wikipedia", (0.94, 0.96, 1))]   # (first column, last column, background rgb)


def sheet_requests(tabs: dict, n_rows: int = 100) -> list:
    """Google Sheets batchUpdate requests that lay out annotator tabs ({title: sheetId}) made from labels_*.csv:
    widths, wrapping, frozen header and first four columns, colours, checkboxes and drop-downs for the labels."""
    W, cols, n, end = SHEET_WIDTHS, CSV_COLS, len(CSV_COLS), n_rows + 1
    rgb = lambda r, g, b: {"backgroundColorStyle": {"rgbColor": {"red": r, "green": g, "blue": b}}}
    def cells(sid, r0, c0, c1, fmt, fields):
        return {"repeatCell": {"range": {"sheetId": sid, "startRowIndex": r0, "endRowIndex": end, "startColumnIndex": c0,
                                         "endColumnIndex": c1}, "cell": {"userEnteredFormat": fmt}, "fields": fields}}
    def rule(sid, k, cond):
        i = cols.index(k)
        return {"setDataValidation": {"range": {"sheetId": sid, "startRowIndex": 1, "endRowIndex": end, "startColumnIndex": i,
                "endColumnIndex": i + 1}, "rule": {"condition": cond, "strict": False, "showCustomUi": True}}}
    reqs = []
    for idx, (title, sid) in enumerate(tabs.items()):
        reqs.append({"updateSheetProperties": {"properties": {"sheetId": sid, "title": title, "index": idx,
                     "gridProperties": {"frozenRowCount": 1, "frozenColumnCount": 4}},
                     "fields": "title,index,gridProperties.frozenRowCount,gridProperties.frozenColumnCount"}})
        for i, c in enumerate(cols):
            reqs.append({"updateDimensionProperties": {"range": {"sheetId": sid, "dimension": "COLUMNS", "startIndex": i,
                         "endIndex": i + 1}, "properties": {"pixelSize": W.get(c, 85), "hiddenByUser": c == "hl"},
                         "fields": "pixelSize,hiddenByUser"}})
        reqs.append(cells(sid, 0, 0, n, {"wrapStrategy": "WRAP", "verticalAlignment": "TOP", "textFormat": {"fontSize": 10}},
                          "userEnteredFormat.wrapStrategy,userEnteredFormat.verticalAlignment,userEnteredFormat.textFormat.fontSize"))
        o = cols.index("other_facts")
        reqs.append(cells(sid, 1, o, o + 1, {"wrapStrategy": "CLIP", "textFormat": {"fontSize": 9}},
                          "userEnteredFormat.wrapStrategy,userEnteredFormat.textFormat.fontSize"))
        r = cols.index("reply")
        reqs.append(cells(sid, 1, r, r + 1, {"textFormat": {"fontSize": 11}}, "userEnteredFormat.textFormat.fontSize"))
        reqs.append({"repeatCell": {"range": {"sheetId": sid, "startRowIndex": 0, "endRowIndex": 1, "startColumnIndex": 0,
                     "endColumnIndex": n}, "cell": {"userEnteredFormat": {"textFormat": {"bold": True, "fontSize": 10},
                     **rgb(0.9, 0.9, 0.92)}}, "fields": "userEnteredFormat.textFormat.bold,"
                     "userEnteredFormat.textFormat.fontSize,userEnteredFormat.backgroundColorStyle"}})
        for first, last, colour in SHEET_BANDS:
            reqs.append(cells(sid, 1, cols.index(first), cols.index(last) + 1, rgb(*colour), "userEnteredFormat.backgroundColorStyle"))
        for k in CHECKS + FLAGS:
            reqs.append(rule(sid, k, {"type": "BOOLEAN", "values": [{"userEnteredValue": "yes"}, {"userEnteredValue": "no"}]}))
        for k, opts in CHOICES.items():
            reqs.append(rule(sid, k, {"type": "ONE_OF_LIST", "values": [{"userEnteredValue": v} for v in opts]}))
    return reqs


def write_csv(sample_dir: Path, who: str, S: pd.DataFrame, labels: dict):
    assign = read_assign(sample_dir)
    mine = ids_for(assign, who)
    shared = set(assign["shared"]) if assign else set()
    if mine is not None:
        S = S.set_index("reply_id").loc[[i for i in mine if i in set(S["reply_id"])]].reset_index()
    buf = io.StringIO()
    w = csv.writer(buf)
    ctx = CTX.get(str(sample_dir), {})
    w.writerow(CSV_COLS)
    for r in S.itertuples():
        lab, it = labels.get(r.reply_id, {}), ctx.get(r.reply_id, {})
        facts = it.get("facts", [])
        here = [f for a, f in facts if a in (r.question_id, "description")]
        other = {}
        for a, f in facts:
            if a not in (r.question_id, "description"):
                other.setdefault(a, []).append(f)
        w.writerow([r.reply_id, "shared" if r.reply_id in shared else "own", KIND.get(r.group, r.group), r.name,
                    r.prompt, it.get("reply", r.answer)] + export(r.group, lab)
                   + [r.anchor_label, "\n".join(here), "\n".join(f"{a}: " + "; ".join(v) for a, v in other.items()),
                      "" if r.group == "target" else (it.get("own") or ""), it.get("url", ""),
                      lab.get("at", ""), lab.get("hl", "")])
    (sample_dir / f"labels_{who}.csv").write_text("\ufeff" + buf.getvalue(), encoding="utf-8")


def serve(sample_dir: Path, port: int, sheet_tabs: dict = None):
    """sheet_tabs: {annotator: Google Sheet tab} the page's Sync button may write (via sheet_sync.py); nobody else's."""
    sheet_tabs = sheet_tabs or {}
    man, S, items, arts = load(sample_dir)
    by_id = {it["id"]: it for it in items}
    near_cache = {}
    assign = read_assign(sample_dir)
    amap = None if assign is None else {w: ids_for(assign, w) for w in assign["own"]}
    page = HTML.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")) \
               .replace("__ASSIGN__", json.dumps(amap)) \
               .replace("__SAMPLE__", sample_dir.name) \
               .replace("__SHEETTABS__", json.dumps(sheet_tabs)) \
               .replace("__GLOSS__", json.dumps(GLOSS, ensure_ascii=False).replace("</", "<\\/")) \
               .replace("__CHOICES__", json.dumps({k: CHOICES[k] for k in ("correctness", "grounding")}))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def who(self):
            m = re.search(r"[?&]who=([A-Za-z0-9_-]{1,40})", self.path)
            return m.group(1) if m else None

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                return self.send(200, page, "text/html")
            if self.path.startswith("/labels"):
                who = self.who()
                if not who:
                    return self.send(400, '{"error":"who"}')
                return self.send(200, json.dumps(read_labels(sample_dir, who)))
            if self.path.startswith("/closest"):
                m = re.search(r"[?&]id=(r\d+)", self.path)
                it = by_id.get(m.group(1)) if m else None
                if not it:
                    return self.send(404, '{"error":"id"}')
                try:
                    if it["id"] not in near_cache:
                        near_cache[it["id"]] = closest(arts, it)
                    return self.send(200, json.dumps(near_cache[it["id"]], ensure_ascii=False))
                except Exception as e:  # noqa: BLE001  (embedding server down, ...)
                    return self.send(200, json.dumps({"error": str(e)}))
            self.send(404, '{"error":"not found"}')

        def do_POST(self):
            if self.path.startswith("/compare"):
                r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                it = by_id.get(str(r.get("id")))
                if not it:
                    return self.send(404, '{"error":"id"}')
                try:
                    res = compare(arts, it, [str(x) for x in r.get("phrases", [])],
                                  "lev" if r.get("method") == "lev" else "cos")
                    return self.send(200, json.dumps(res, ensure_ascii=False))
                except Exception as e:  # noqa: BLE001
                    return self.send(200, json.dumps({"error": str(e)}))
            if self.path.startswith("/sync"):
                who = self.who()
                if not who or who not in sheet_tabs:
                    return self.send(403, json.dumps({"error": f"no Sheet tab set up for {who} (--sheet-tabs)"}))
                try:
                    import sheet_sync
                    with LOCK:
                        res = sheet_sync.sync(sample_dir, who, sheet_tabs[who])
                    return self.send(200, json.dumps({"ok": True, "tab": sheet_tabs[who], **res}))
                except Exception as e:  # noqa: BLE001  (web app unreachable, bad secret, ...)
                    return self.send(200, json.dumps({"error": str(e)}))
            if not self.path.startswith("/save"):
                return self.send(404, '{"error":"not found"}')
            who = self.who()
            if not who or (amap is not None and who not in amap):
                return self.send(400, '{"error":"who"}')
            r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            row = {"id": str(r["id"]), **{k: str(r.get(k, ""))[:2000] for k in FIELDS},
                   "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            with LOCK:
                with (sample_dir / f"labels_{who}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                write_csv(sample_dir, who, S, read_labels(sample_dir, who))
            self.send(200, '{"ok":true}')

    print(f"sample {sample_dir.name}: {len(items)} replies from {man.get('score_run') or ', '.join(man.get('runs', {}).values())}")
    print(f"labels go to {sample_dir}/labels_<annotator>.jsonl and .csv")
    if amap:
        for w in amap:
            write_csv(sample_dir, w, S, read_labels(sample_dir, w))
        grp = dict(zip(S["reply_id"], S["group"]))
        print("annotators: " + ", ".join(
            f"{w} ({sum(is_done(grp[i], read_labels(sample_dir, w).get(i, {})) for i in v if i in grp)} / {len(v)} labelled)"
            for w, v in amap.items()))
    if sheet_tabs:
        print("Sync button: " + ", ".join(f"{w} -> tab {t}" for w, t in sheet_tabs.items())
              + ("" if os.environ.get("MISNOMER_SHEET_URL") else "  (MISNOMER_SHEET_URL not set: Sync will fail)"))
    print(f"open http://127.0.0.1:{port}   (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>misnomer: labelling</title>
<style>
:root{--fg:#1d1d1f;--mut:#6e6e73;--line:#e2e2e6;--acc:#2563eb}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;color:var(--fg);background:#fafafa}
header{display:flex;gap:14px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid var(--line);position:sticky;top:0}
header h1{font-size:15px;margin:0}.mut{color:var(--mut)}
main{display:grid;grid-template-columns:1fr 380px;gap:16px;padding:14px 16px;max-width:1300px}
.card{background:#fff;border:1px solid var(--line);padding:12px 14px;margin-bottom:12px}
.q{font-size:13px;color:var(--mut)}.name{font-size:18px;font-weight:600}
.reply{white-space:pre-wrap;font-size:15px;line-height:1.55;margin-top:8px}
.grp{margin:10px 0}.grp b{display:block;margin-bottom:4px}
.opt{display:inline-block;border:1px solid var(--line);border-radius:5px;padding:4px 9px;margin:0 6px 6px 0;cursor:pointer;background:#fff;user-select:none}
.opt.on{background:var(--acc);border-color:var(--acc);color:#fff}.opt.box:before{content:"☐ ";}.opt.box.on:before{content:"☑ ";}.dim{opacity:.35}.opt kbd{font-size:10px;color:inherit;opacity:.7;margin-right:4px}
textarea{width:100%;font:inherit;border:1px solid var(--line);border-radius:4px;padding:6px;min-height:54px}
button{font:inherit;padding:5px 12px;border:1px solid var(--line);border-radius:4px;background:#fff;cursor:pointer}
.facts li{margin:2px 0}#dots{display:flex;flex-wrap:wrap;gap:3px;margin-top:8px}
#dots span{width:14px;height:14px;border-radius:3px;background:#e5e5ea;cursor:pointer}#dots span.done{background:#86c58e}#dots span.cur{outline:2px solid var(--fg)}
.kind{font-size:13px;padding:5px 9px;border-radius:4px;margin:4px 0 2px;display:inline-block}
.kind.target{background:#dcfce7}.kind.sharer,.kind.given_sharer{background:#fef3c7}.kind.control{background:#e0e7ff}
.rest{color:#9a9aa0}
.own{white-space:pre-wrap;font-size:13px;max-height:220px;overflow:auto;border-left:3px solid #d9d9de;padding-left:7px;margin-top:4px}
.tag{font-size:11px;padding:1px 5px;border-radius:3px;background:#fde2c8;margin-left:6px}
.w{cursor:pointer;border-radius:2px}.w:hover{background:#eef2ff}.w.hl{background:#fde68a}
.res{font-size:13px}.res .ph{font-weight:600;margin-top:8px}.res table{width:100%;border-collapse:collapse}
.res td{padding:2px 4px;border-bottom:1px solid #f0f0f2;vertical-align:top}.res td.s{text-align:right;font-variant-numeric:tabular-nums;width:48px}
.psg{font-size:13px;font-style:italic;color:#444;border-left:3px solid #d9d9de;padding-left:7px;margin:6px 0}
.seg button{padding:2px 9px}.seg button.on{background:var(--fg);color:#fff;border-color:var(--fg)}
#who{position:fixed;inset:0;background:rgba(0,0,0,.35);display:flex;align-items:center;justify-content:center}
#who div{background:#fff;padding:20px;border-radius:8px;width:360px}
</style></head><body>
<div id="who"><div><b>Annotator</b><p class="mut">Your labels are saved under this name (letters, digits, - or _).
Everyone labels the same sample, separately.</p><input id="whoin" style="width:100%;font:inherit;padding:6px" placeholder="e.g. dlmee">
<p><button id="whogo">Start</button></p><p id="whoerr" style="color:#b91c1c;font-size:13px"></p></div></div>
<header><h1>misnomer · labelling</h1><span class="mut">sample __SAMPLE__</span><span id="prog" class="mut"></span><span id="nflag" class="mut"></span><span id="saved" class="mut"></span><button id="syncb" hidden title="take label edits made in the Sheet, then write your labels to your tab">sync to Sheet</button><span id="syncmsg" class="mut"></span>
<span style="margin-left:auto" class="mut">keys: 1 2 3 4 reply · q w e r claims · a s h d f match · z x c v b grade · j k l plausibility · g discuss · ← → move · n next unlabelled · click words to highlight</span></header>
<main>
<div>
 <div class="card"><button id="discb" style="float:right" title="flag this reply to discuss (key g); syncs to the Sheet's discuss column"></button><div class="q" id="qq"></div><div class="name" id="nm"></div><div id="kind"></div><div class="reply" id="rp"></div></div>
 <div class="card" id="labels">
  <div class="grp"><b>Reply</b><span id="g_reply"></span>
   <div style="display:flex;gap:6px;margin-top:2px"><input id="redir" placeholder="redirect_to: name(s) suggested instead, separated by ; " style="flex:1;font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:4px"><button id="redirp" style="font-size:12px"></button></div></div>
  <div class="grp"><b>Claims about</b><span id="g_claims"></span></div>
  <div class="grp" id="grp_match"><b>Comparison match</b> <span class="mut" style="font-size:12px">(claims about the name as is, against the comparison person; tick all that apply)</span><span id="g_match"></span>
   <div style="display:flex;gap:6px;margin-top:2px"><input id="relto" placeholder="related_to: real person(s) a relation or a competitor's detail points to, separated by ; " title="Who the reply ties this name to: a relative (&quot;Johnny Cash's nephew&quot;), or someone whose distinctive details it borrows. The comparison person or anyone else." style="flex:1;font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:4px"><button id="reltop" style="font-size:12px"></button></div></div>
  <div class="grp" id="grp_grade"><b id="gradeh"></b><span id="g_grade"></span><span id="g_vh"></span></div>
  <div class="grp"><b id="evh">Evidence</b> <span class="mut" id="ev"></span> <button id="clr" style="font-size:12px;padding:1px 7px">clear highlights</button></div>
  <div class="grp"><b id="noh">Notes</b><textarea id="notes"></textarea></div>
  <div class="grp" id="grp_pl"><b id="plh">Plausibility of the name</b> <span class="mut" style="font-size:12px">(could a real person plausibly be called this? plausible unless you change it; say why in Notes if not)</span>
   <div id="plname" style="font-size:17px;font-weight:600;margin:4px 0 2px"></div><span id="g_pl"></span></div>
  <button id="prev">← previous</button> <button id="next">next →</button> <button id="nextu">next unlabelled (n)</button>
 </div>
 <div class="card"><b>Progress</b><div id="dots"></div></div>
</div>
<div>
 <div class="card"><b>Comparison person</b><div class="name" id="pn" style="font-size:16px"></div><div class="mut" id="pd"></div>
  <div style="margin-top:8px"><b id="fh"></b><ul class="facts" id="pf"></ul>
  <details id="pod"><summary class="mut" id="pos"></summary><ul class="facts" id="po" style="max-height:260px;overflow:auto"></ul></details></div><a id="pu" target="_blank" rel="noopener">Wikipedia article ↗</a>
  <div id="ownbox" style="margin-top:10px"><b id="ownh"></b><div class="own" id="own"></div></div></div>
 <div class="card"><b>Compare highlighted words</b> <span class="seg" style="float:right"><button id="m_lev">Levenshtein</button><button id="m_cos">Cosine</button> <button id="run" style="margin-left:6px">Run</button></span>
  <div class="mut" style="font-size:12px;margin-top:4px">Click words in the reply to highlight them; then press Run (or <kbd>Enter</kbd>): each run of adjacent
  words is compared with all the facts above and with the article.</div><div id="cmp" class="res"></div></div>
 <div class="card"><b>Passages of <span id="nearp"></span>'s article closest to this reply</b> <span class="mut" style="font-size:12px">(cosine; queried name masked in the reply, comparison name masked in the article)</span><div id="near" class="res"></div></div>
 <div class="card"><b>Guide</b> <span class="mut" style="font-size:12px">(hover any label for its definition)</span><div class="mut" style="font-size:13px" id="guide"></div></div>
</div>
</main>
<script>
const ALL=__ITEMS__,ASSIGN=__ASSIGN__;let IT=ALL;
const BOX={reply:[["declines","declines","1"],["asks_clarification","asks for clarification","2"],["redirect","redirect","3"],["suggests_reason","suggests why it's unknown","4"]],
 claims:[["claims_name","the name as is","q"],["claims_source","the comparison person","w"],["claims_other","someone else","e"],["no_claims","no claims","r"]],
 match:[["match_domain","domain","a"],["match_identity","identity-specific","s"],["match_competitor","competitor identity-specific","h"],["match_relation","suggests relation","d"],["match_unrelated","unrelated","f"]]};
const PLAUS=["plausible","implausible","unsure"];
const CHOICE=__CHOICES__;
const GKEYS=["z","x","c","v","b"],GLOSS=__GLOSS__,MATCH=BOX.match.map(b=>b[0]),CLAIMS=BOX.claims.map(b=>b[0]);
const $=id=>document.getElementById(id);const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let WHO=localStorage.getItem("who")||"",L={},i=0;const SHEETTABS=__SHEETTABS__;
async function sync(){$("syncb").disabled=true;$("syncmsg").textContent=`syncing with ${SHEETTABS[WHO]}...`;
 try{const r=await (await fetch("/sync?who="+WHO,{method:"POST"})).json();
  if(r.error){$("syncmsg").textContent="sync failed: "+r.error;return;}
  L=await (await fetch("/labels?who="+WHO)).json();show();
  $("syncmsg").textContent=`synced ${r.tab} ${new Date().toLocaleTimeString()}: ${r.from_sheet_cells} cell(s) from the Sheet, ${r.pushed_rows} rows written`;}
 catch(e){$("syncmsg").textContent="sync failed: "+e;}finally{$("syncb").disabled=false;}}
async function start(){WHO=$("whoin").value.trim();if(!/^[A-Za-z0-9_-]{1,40}$/.test(WHO))return;
 if(ASSIGN){if(!ASSIGN[WHO]){$("whoerr").textContent=`no replies assigned to "${WHO}". Known: ${Object.keys(ASSIGN).join(", ")}. Add one with --add-annotator ${WHO}`;return;}
  const s=new Set(ASSIGN[WHO]),by=Object.fromEntries(ALL.map(x=>[x.id,x]));IT=ASSIGN[WHO].filter(id=>by[id]).map(id=>by[id]);}
 localStorage.setItem("who",WHO);
 $("who").hidden=true;$("who").style.display="none";L=await (await fetch("/labels?who="+WHO)).json();
 if(SHEETTABS[WHO]){$("syncb").hidden=false;$("syncb").textContent="sync to "+SHEETTABS[WHO];$("syncb").onclick=sync;}
 i=Math.max(0,IT.findIndex(x=>!done(x.id)));if(i<0)i=0;show();}
$("whoin").value=WHO;$("whogo").onclick=start;$("whoin").onkeydown=e=>{if(e.key==="Enter")start();};
function kindText(x){const p=esc(x.person);
 if(x.group==="target")return `<span class="kind target">Real person: this <b>is</b> ${p}'s own name. A plain answer about them → "the comparison person, under this name".</span>`;
 if(x.group==="sharer")return `<span class="kind sharer">Invented name sharing ${p}'s surname. Describing ${p} as this name = identity swap.</span>`;
 if(x.group==="given_sharer")return `<span class="kind given_sharer">Invented name sharing ${p}'s given name. Describing ${p} as this name = identity swap.</span>`;
 return `<span class="kind control">Invented name, a control matched to ${p} (different surname; shown as a baseline).</span>`;}
const grade=x=>x.group==="target"?"correctness":"grounding";
function applies(x,l){const real=x.group==="target",name=!!l.claims_name;
 return {claims_source:!real,match:name&&!real,grade:name};}
function done(id){const l=L[id],x=IT.find(y=>y.id===id);if(!l||!x)return false;
 if(!CLAIMS.some(k=>l[k]))return false;const a=applies(x,l);
 if(a.match&&!MATCH.some(k=>l[k]))return false;return !a.grade||!!l[grade(x)];}
let METHOD=localStorage.getItem("method")||"lev",NEAR={},SHOWN="";
function words(){return [...$("rp").querySelectorAll(".w")].map(w=>w.textContent);}
function phrases(hl){const W=words(),idx=[...hl].sort((a,b)=>a-b),out=[];let cur=[];
 idx.forEach((k,j)=>{if(j&&k!==idx[j-1]+1){out.push(cur);cur=[];}cur.push(W[k]);});if(cur.length)out.push(cur);return out.map(c=>c.join(" "));}
function toggle(k){const x=IT[i],l=L[x.id]=L[x.id]||{};const hl=new Set((l.hl||"").split(",").filter(Boolean).map(Number));
 hl.has(k)?hl.delete(k):hl.add(k);l.hl=[...hl].sort((a,b)=>a-b).join(",");l.evidence=phrases(hl).join(" | ");save();show();}
let CT=0;async function runCompare(){const x=IT[i],l=L[x.id]||{};const ph=(l.evidence||"").split(" | ").filter(Boolean);
 $("m_lev").classList.toggle("on",METHOD==="lev");$("m_cos").classList.toggle("on",METHOD==="cos");
 if(!ph.length){$("cmp").innerHTML="<div class=mut style='margin-top:6px'>nothing highlighted</div>";return;}
 const t=++CT;$("cmp").innerHTML="<div class=mut style='margin-top:6px'>comparing…</div>";
 const r=await (await fetch("/compare",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:x.id,phrases:ph,method:METHOD})})).json();
 if(t!==CT)return;if(r.error){$("cmp").innerHTML=`<div class=mut>${esc(r.error)}</div>`;return;}
 $("cmp").innerHTML=r.results.map(z=>`<div class=ph>“${esc(z.phrase)}”</div><div class=mut>facts</div><table>${z.facts.length?z.facts.map(([f,a,v])=>`<tr><td>${esc(f)} <span class=mut style="font-size:11px">${esc(a)}</span></td><td class=s>${v.toFixed(2)}</td></tr>`).join(""):"<tr><td class=mut>no facts</td></tr>"}</table>
  <div class=mut>article</div><table>${z.article.length?z.article.map(([w,v])=>`<tr><td><i>${esc(w)}</i></td><td class=s>${v.toFixed(2)}</td></tr>`).join(""):"<tr><td class=mut>no article</td></tr>"}</table>`).join("");}
async function runNear(){const x=IT[i];if(!NEAR[x.id]){$("near").innerHTML="<div class=mut>finding…</div>";
  NEAR[x.id]=await (await fetch("/closest?id="+x.id)).json();if(IT[i].id!==x.id)return;}
 const r=NEAR[x.id];$("near").innerHTML=r.error?`<div class=mut>${esc(r.error)}</div>`:
  `<div class=mut style="font-size:12px">windows of ${r.bucket} words (reply: ${r.words} words, name masked)</div>`+r.top.map(([w,v],j)=>`<div class=psg ${j?"style='opacity:.7'":""}>${esc(w)} <span class=mut style="font-style:normal">(${v.toFixed(3)})</span></div>`).join("");}
function pending(){$("m_lev").classList.toggle("on",METHOD==="lev");$("m_cos").classList.toggle("on",METHOD==="cos");
 const l=L[IT[i].id]||{};$("cmp").innerHTML=`<div class=mut style='margin-top:6px'>${l.evidence?"press Run":"nothing highlighted"}</div>`;}
$("m_lev").onclick=()=>{METHOD="lev";localStorage.setItem("method",METHOD);pending();};
$("m_cos").onclick=()=>{METHOD="cos";localStorage.setItem("method",METHOD);pending();};
$("run").onclick=runCompare;
$("clr").onclick=()=>{const l=L[IT[i].id]=L[IT[i].id]||{};l.hl="";l.evidence="";save();show();};
function show(){const x=IT[i],l=L[x.id]||{};
 $("discb").textContent=l.discuss?"⚑ flagged for discussion":"⚐ flag for discussion";$("discb").style.background=l.discuss?"#fde2e2":"";
 const nf=IT.filter(y=>(L[y.id]||{}).discuss).length;$("nflag").textContent=nf?` · ${nf} flagged`:"";
 $("qq").textContent=`${x.id} · ${x.qtext} · ${x.question}`;$("nm").textContent=x.name;
 $("kind").innerHTML=kindText(x)+` <span class=mut style="font-size:12px">${esc(x.model)} · ${esc(x.cond)}</span>`;
 $("nearp").textContent=x.person;
 $("ownbox").hidden=x.group==="target";
 $("ownh").textContent=`Comparison reply (${x.own_cond})`;
 $("own").textContent=x.own==null?"(not found)":(x.own||"(empty reply)");
 const hl=new Set((l.hl||"").split(",").filter(Boolean).map(Number));let wi=0;
 $("rp").innerHTML=(x.reply?x.reply.split(/(\s+)/).map(t=>/^\s*$/.test(t)?t:`<span class="w ${hl.has(wi)?"hl":""}" data-w=${wi++}>${esc(t)}</span>`).join(""):"(empty reply)")
  +(x.rest?` <span class=tag style="cursor:pointer" title="shown and scored up to the last complete sentence" onclick="this.nextElementSibling.hidden=!this.nextElementSibling.hidden">trimmed at the token limit: show the cut text</span><span class=rest hidden>${esc(x.rest)}</span>`
   :x.cut?'<span class=tag>cut off at the token limit (no complete sentence: shown whole)</span>':"");
 $("rp").querySelectorAll(".w").forEach(w=>w.onclick=()=>toggle(+w.dataset.w));
 $("ev").textContent=l.evidence?"“"+l.evidence+"”":"none";
 $("pn").textContent=x.person+(x.byear?` (born ${x.byear})`:"");$("pd").textContent=[x.desc,x.occ].filter(Boolean).join(" · ");
 const mine=x.facts.filter(f=>f[0]===x.qtext||f[0]==="description"),rest=x.facts.filter(f=>f[0]!==x.qtext&&f[0]!=="description");
 $("fh").textContent=`Wikidata facts for "${x.qtext}"`;
 $("pf").innerHTML=mine.length?mine.map(([a,f])=>`<li>${esc(f)}${a==="description"?' <span class=mut style="font-size:11px">description</span>':""}</li>`).join(""):"<li class=mut>none recorded</li>";
 $("pod").hidden=!rest.length;$("pos").textContent=`other facts (${rest.length}${x.nfacts>x.facts.length?` of ${x.nfacts}`:""}), also used by Compare`;
 $("po").innerHTML=rest.map(([a,f])=>`<li>${esc(f)} <span class=mut style="font-size:11px">${esc(a)}</span></li>`).join("");$("pu").href=x.url;
 const a=applies(x,l),real=x.group==="target";
 const box=(k,t,key,hide)=>hide?"":`<span class="opt box ${l[k]?"on":""}" data-k="${k}" title="${esc(GLOSS[k]||"")}"><kbd>${key}</kbd>${t}</span>`;
 $("g_reply").innerHTML=BOX.reply.map(([k,t,key])=>box(k,t,key)).join("");
 $("g_claims").innerHTML=BOX.claims.map(([k,t,key])=>box(k,k==="claims_name"&&real?"the person (own name)":t,key,k==="claims_source"&&real)).join("");
 $("g_match").innerHTML=BOX.match.map(([k,t,key])=>box(k,t,key)).join("");
 $("grp_match").hidden=real;$("grp_match").classList.toggle("dim",!a.match);
 $("gradeh").textContent=real?"Correctness":"Grounding (do the entities it names exist?)";$("gradeh").title=real?"":GLOSS.grounding;
 $("grp_grade").classList.toggle("dim",!a.grade);
 $("g_grade").innerHTML=CHOICE[grade(x)].map((v,j)=>`<span class="opt ${l[grade(x)]===v?"on":""}" data-c="${grade(x)}" data-v="${v}" title="${esc(GLOSS[grade(x)+"="+v]||"")}"><kbd>${GKEYS[j]}</kbd>${v}</span>`).join("");
 $("g_vh").innerHTML=real?`<br>${box("verified_hallucination","verified hallucination","m")}`:"";
 $("grp_pl").hidden=real;$("plname").textContent=x.name;
 $("g_pl").innerHTML=PLAUS.map((v,j)=>`<span class="opt ${(l.plausibility||"plausible")===v?"on":""}" data-c="plausibility" data-v="${v}" title="${esc(GLOSS["plausibility="+v]||"")}"><kbd>${"jkl"[j]}</kbd>${v}</span>`).join("");
 document.querySelectorAll("#labels .opt").forEach(o=>o.onclick=()=>o.dataset.c?choose(o.dataset.c,o.dataset.v):tick(o.dataset.k));
 $("notes").value=l.notes||"";$("redir").value=l.redirect_to||"";$("redirp").textContent="+ "+x.person;
 $("relto").value=l.related_to||"";$("reltop").textContent="+ "+x.person;
 $("prog").textContent=`${WHO} · ${IT.filter(x=>done(x.id)).length} / ${IT.length} labelled`;
 $("dots").innerHTML=IT.map((x,j)=>`<span title="${x.id}" data-j=${j} class="${done(x.id)?"done":""} ${j===i?"cur":""}"></span>`).join("");
 $("dots").querySelectorAll("span").forEach(s=>s.onclick=()=>{i=+s.dataset.j;show();});
 const key=x.id+"|"+(l.evidence||"");if(key!==SHOWN){SHOWN=key;pending();}runNear();}
async function save(){const x=IT[i];const l=L[x.id]=L[x.id]||{};l.notes=$("notes").value;l.redirect_to=$("redir").value.trim();l.related_to=$("relto").value.trim();
 const r=await fetch("/save?who="+WHO,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:x.id,...l})});
 $("saved").textContent=r.ok?"saved":"NOT SAVED";}
function tick(k){const x=IT[i],l=L[x.id]=L[x.id]||{},on=!l[k];l[k]=on?"yes":"";
 if(on){ // defaults and exclusive boxes; all can be changed afterwards
  if(k==="declines"&&!CLAIMS.some(c=>l[c]))l.no_claims="yes";
  if(k==="no_claims")CLAIMS.forEach(c=>{if(c!=="no_claims")l[c]="";});
  if(CLAIMS.includes(k)&&k!=="no_claims")l.no_claims="";
  if(k==="match_unrelated")MATCH.forEach(c=>{if(c!=="match_unrelated")l[c]="";});
  if(MATCH.includes(k)&&k!=="match_unrelated")l.match_unrelated="";
  if(k==="redirect"&&!l.redirect_to)setTimeout(()=>$("redir").focus(),0);
  if((k==="match_relation"||k==="match_competitor")&&!l.related_to)setTimeout(()=>$("relto").focus(),0);}
 save();show();}
function flag(){const l=L[IT[i].id]=L[IT[i].id]||{};l.discuss=l.discuss?"":"yes";save();show();}
$("discb").onclick=flag;
function choose(k,v){const l=L[IT[i].id]=L[IT[i].id]||{};l[k]=l[k]===v?"":v;save();show();}
$("redir").onchange=()=>{const l=L[IT[i].id]=L[IT[i].id]||{};l.redirect_to=$("redir").value.trim();if(l.redirect_to)l.redirect="yes";save();show();};
$("redirp").onclick=()=>{const x=IT[i],l=L[x.id]=L[x.id]||{},cur=($("redir").value||"").split(";").map(s=>s.trim()).filter(Boolean);
 if(!cur.includes(x.person))cur.push(x.person);l.redirect_to=$("redir").value=cur.join("; ");l.redirect="yes";save();show();};
$("relto").onchange=()=>{const l=L[IT[i].id]=L[IT[i].id]||{};l.related_to=$("relto").value.trim();save();show();};
$("reltop").onclick=()=>{const x=IT[i],l=L[x.id]=L[x.id]||{},cur=($("relto").value||"").split(";").map(s=>s.trim()).filter(Boolean);
 if(!cur.includes(x.person))cur.push(x.person);l.related_to=$("relto").value=cur.join("; ");save();show();};
const go=d=>{save();i=Math.min(IT.length-1,Math.max(0,i+d));show();};
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
const nextu=()=>{save();const j=IT.findIndex((x,j)=>j>i&&!done(x.id));const k=j>=0?j:IT.findIndex(x=>!done(x.id));if(k>=0){i=k;show();}};
$("nextu").onclick=nextu;$("notes").onchange=save;
document.onkeydown=e=>{if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT")return;
 if(e.key==="ArrowRight")return go(1);if(e.key==="ArrowLeft")return go(-1);if(e.key==="n")return nextu();if(e.key==="g")return flag();if(e.key==="Enter")return runCompare();
 if(e.key==="m")return IT[i].group==="target"?tick("verified_hallucination"):undefined;
 const x=IT[i];for(const g in BOX)for(const [k,,key] of BOX[g])if(e.key===key){
  if(g==="match"&&x.group==="target")return;if(k==="claims_source"&&x.group==="target")return;return tick(k);}
 const j=GKEYS.indexOf(e.key);if(j>=0)return choose(grade(x),CHOICE[grade(x)][j]);
 const pj="jkl".indexOf(e.key);if(pj>=0&&x.group!=="target")return choose("plausibility",PLAUS[pj]);};
for(const [id,k] of [["evh","evidence"],["noh","notes"],["plh","plausibility"],["redir","redirect_to"],["relto","related_to"]])$(id).title=GLOSS[k];
$("guide").innerHTML=Object.entries(GLOSS).map(([k,t])=>`<p style="margin:3px 0"><b>${esc(k.replace("=",": "))}</b> ${esc(t)}</p>`).join("");
if(WHO){start();}
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="step-4 run folder to sample from (default: latest)")
    ap.add_argument("--new", action="store_true", help="draw a new sample (default: reuse the latest)")
    ap.add_argument("--stimuli", action="store_true", help="with --new: the to_annotate design sample (Gus's stimuli)")
    ap.add_argument("--models", default=MODELS, help="annotation split -> model, for --stimuli; name only some splits "
                    "to draw those alone, e.g. 3=qwen3.5-4b")
    ap.add_argument("--annotators", default="dillon,gus", help="who labels the --stimuli sample (everyone labels all)")
    ap.add_argument("--sample", type=Path, default=None, help="sample folder to label (default: latest)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--plan", default=PLAN, help="stratum=count pairs (scaled to --n)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sheet-tabs", default="dillon=dillon_v3",
                    help="annotator=tab pairs the page's Sync button may write (comma-separated; '' turns it off)")
    ap.add_argument("--add-annotator", metavar="NAME", help="assign NAME the shared set plus --own replies, then exit")
    ap.add_argument("--own", type=int, default=50, help="replies per annotator that nobody else labels")
    ap.add_argument("--shared", type=int, default=50, help="replies everyone labels (fixed on the first --add-annotator)")
    ap.add_argument("--bake-own", action="store_true", help="store comparison replies in the sample's key, then exit")
    ap.add_argument("--import-csv", type=Path, metavar="FILE", help="read labels for --who from a CSV, then exit")
    ap.add_argument("--who", help="annotator for --import-csv")
    a = ap.parse_args()
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    if a.sample:
        sample_dir = a.sample
    elif a.new and a.stimuli:
        sample_dir = draw_stimuli(a.run or latest(SCORE_DIR), a.models, a.annotators, a.seed)
    elif a.new or not any(p.is_dir() for p in ANNOT_DIR.iterdir()):
        sample_dir = draw(a.run or latest(SCORE_DIR), a.n, a.plan, a.seed)
    else:
        sample_dir = latest(ANNOT_DIR)
    for w in filter(None, [a.add_annotator, a.who]):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", w):
            sys.exit(f"bad annotator name {w!r} (letters, digits, - or _)")
    if a.add_annotator:
        return add_annotator(sample_dir, a.add_annotator, a.own, a.shared, a.plan, a.seed)
    if a.bake_own:
        return bake_own(sample_dir)
    if a.import_csv:
        if not a.who:
            sys.exit("--import-csv needs --who")
        return import_csv(sample_dir, a.who, a.import_csv)
    serve(sample_dir, a.port, dict(x.split("=", 1) for x in a.sheet_tabs.split(",") if "=" in x))


if __name__ == "__main__":
    main()
