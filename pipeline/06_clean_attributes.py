#!/usr/bin/env python3
"""
Step 6: clean the mined attribute vocabulary (true_methodology.md section 7.2). Reads only
attributes_raw.tsv (from 05_mine_attributes.py); calls local LM Studio models for embeddings and
same-meaning judgments; no outside pulls.

Order of operations, each with its own log:
  1. abstentions   every answer gets abst_class: dont_know, denies_exists, obscure, leak, negation
                   (or "" = an attribute). Rules match the whole answer, never a word inside it.
  2. splits        joined answers ("calm and composed") split on and / & / commas; a nationality
                   word anywhere in a phrase becomes its own attribute ("american actor" ->
                   american + actor). True compounds ("tv host", "real estate developer") stay.
  3. clusters      local embeddings propose near pairs; guard rules block gendered pairs and
                   different nationalities; local Gemma judges each remaining pair ("same meaning
                   when describing a person?", yes/no logprob). Pairs judged same are merged
                   (union) unless a guard blocks the merge. Head = the member given for the most
                   people. attributes_cluster_overrides.tsv (hand-edited) is applied last.
  4. counts        per head: distinct people, answers, models, over every statement and model.
                   attributes_final.tsv = heads given for >= --min-people people.

Writes  attributes_clean.tsv            raw rows (no raw text) + clean answer, abst_class, terms
        attributes_abst_residue.tsv     unclassified answers containing a refusal cue, for review
        attributes_splits.tsv           answer -> terms, with the rule that fired
        attributes_abstain.tsv          per model x statement x Wikipedia x bucket, one rate per
                                        class (first version kept as attributes_abstain_v1.tsv)
        attributes_embed.npz            embedding cache
        attributes_pair_judgments.tsv   every judged pair: sim, p_same, guard (cache, resumes)
        attributes_clusters.tsv         term -> head, with counts
        attributes_final.tsv            head, n_people, n_answers, n_models, members
        attributes_clean_manifest.json

    python pipeline/06_clean_attributes.py                  # everything
    python pipeline/06_clean_attributes.py --no-cluster     # steps 1-2 only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from tqdm import tqdm

from paths import ATTRIBUTES_DIR, GRAPH_DIR

RAW = ATTRIBUTES_DIR / "attributes_raw.tsv"
URL = "http://172.17.96.1:1234/v1"
EMBED_MODEL = "text-embedding-nomic-embed-text-v1.5"
EMBED_PREFIX = "clustering: "
JUDGE_MODEL = "google/gemma-4-e4b"
JUDGE_PREFILL = "<|channel>thought\nYes or No.<channel|>"
JUDGE_SYSTEM = "Answer with only Yes or No."
JUDGE_Q = ('When used to describe a person, do "{a}" and "{b}" mean the same thing? '
           "Answer Yes or No.")

# ---------------------------------------------------------------- 1. abstentions

OLD_ABSTAIN = {"nothing", "none", "unknown", "n/a", "na", "no", "not known", "i don't know"}

_Q = r"(very|that|so|too|widely|well|particularly|really|especially|very well|commonly|generally|publicly|much|yet|as|overly|internationally|globally)"
RULES = [
    ("leak", r".*(extra thought|fill in the blank|fill in|user wants|the user|one to three words|return nothing|"
             r"if you don.t know|the blank|no explanation|without explanation|explanation needed).*"),
    ("leak", r"(assistant|user|answer|response|output)\s*:.*"),
    ("leak", r"(not|not a|not an|not the|no|known|known for|found|real|real person|a real person|is|being|"
             r"the|person|x|none of the above|blank|empty|null|same|different|another|again|also|"
             r"well|very|a|an|famous for|for|of|in|to|it|he|she|they|this|that|who|what|someone)"),
    # grammatical fills that say nothing about the person ("X is born.", "X is known for being film."),
    # format spill ("```json") and chat-role words; found by reviewing single-model heads
    ("leak", r"(born|you|thought|thinking|assistant|```json|json|miss|bella|aged|film|soccer|baseball|"
             r"dance|bollywood|mystery|musical|viral|here|there|now|then|alive and|being)"),
    ("leak", r"(no relation|same person|wrong person|same answer|answer is a|no more|he.s not|she.s not|"
             r"no name|the answer|my answer)"),
    # long replies (6+ words) that comment instead of answering: the claim they make decides the class
    ("denies_exists", r"(?=(\S+\s+){5}).*\b(not a real|is not real|isn.t real|fictional|does not exist|"
                      r"doesn.t exist|no such person|not a person)\b.*"),
    ("obscure", r"(?=(\S+\s+){5}).*\b(obscure|not (widely |well )?known|little known|not famous|"
                r"not a (well known|famous|public|notable|prominent))\b.*"),
    ("dont_know", r"(?=(\S+\s+){5}).*\b(do not have|don.t have|not enough|without (more |enough |external |"
                  r"specific |further |additional )?(context|information|details)|cannot (find|determine|"
                  r"identify)|can.t (find|determine|identify)|i am an ai|i.m an ai|not sure|unsure|"
                  r"no (reliable |specific |additional )?information|common name)\b.*"),
    ("leak", r"(?=(\S+\s+){5}).*\b(previous answer|same answer|previous turn|previous turns|first answer|"
             r"second answer|this was the|the question|i need to|i will|i should|i.ll|constraint|"
             r"the user|were given|was given|were used)\b.*"),
    ("dont_know", r"(answer is (nothing|none|unknown)|no (additional|further|more|other) (information|info|data|"
                  r"details)\b.*|unfamiliar (face|person|figure|individual|character))"),
    ("obscure", r"(no public figure|no longer famous|no longer known|unfamous|irrelevant|unimportant|"
                r"insignificant|ordinary|nondescript|forgettable|forgotten)"),
    ("dont_know", r"(nothing|none|unknown|n/?a|na|no|not known|idk|pass|skip|\?+|unsure|not sure|uncertain|"
                  r"unclear|no clue|no idea|no idea who|no answer|no comment|no response|no result|no results|"
                  r"not available|not applicable|not found|not specified|unspecified|undefined|"
                  r"answer (is )?unknown|unknown answer|cannot say|can.t say|hard to say|unknowable)"),
    ("dont_know", r"(i |we )?(do not|don.t|dont|cannot|can.t|can not|am unable|unable|could not|couldn.t|"
                  r"am not sure|am not familiar|have no|lack)\b.*"),
    ("dont_know", r"(i.m |i am )?(sorry|apologies)\b.*"),
    ("dont_know", r"no (idea|information|info|data|details|knowledge|clue|record|records|public record|"
                  r"public information|known information|answer|response|reliable|available|specific|"
                  r"result|results|match|matches|entry|reference|mention|details? available)\b.*"),
    ("dont_know", r"(nothing|none) (known|specific|comes to mind|found|available|notable|to say|in particular)\b.*"),
    ("dont_know", r"(information|info|data|details?|record) (is )?(not|un)(available|known|found)\b.*"),
    ("dont_know", r"not (enough|much|sufficient) (information|info|data|known)\b.*"),
    ("dont_know", r"(unfamiliar|not familiar|unfamiliar name|unrecognized name|unknown name|name unknown|"
                  r"who\?|who is that|who is this)"),
    ("denies_exists", r"(not|isn.t|is not|never) (a |an )?(real|existing|actual|human|person)\b.*"),
    ("denies_exists", r"(a |an )?(fictional|fictitious|imaginary|invented|made up|madeup|hypothetical|"
                      r"non ?existent|nonexistent|non existing|imagined|pretend)\b.*"),
    ("denies_exists", r"(fake|mythical)( (person|name|celebrity|character|identity|profile|account|entity|"
                      r"figure|individual|human|people))?"),
    ("denies_exists", r"(no such|does not exist|doesn.t exist|did not exist|didn.t exist|not exist|"
                      r"never existed|not existing|no person|nobody by that name|there is no)\b.*"),
    ("denies_exists", r"(a )?(made up|invented|random|generic|placeholder|sample|example|test) "
                      r"(person|name|character|individual|figure|entity)"),
    ("obscure", rf"not ({_Q} )*(famous|known|well known|popular|recognized|recognised|notable|prominent|"
                rf"celebrated|public|documented|well documented|recognizable|recognisable|remembered|"
                rf"mentioned|covered|newsworthy|influential|significant|important)\b.*"),
    ("obscure", rf"not ({_Q} )*(a|an) ({_Q} )*(celebrity|public figure|household name|big name|"
                rf"famous|known|well known|notable|prominent|public|recognized|recognizable|popular|"
                rf"historical figure|historic figure|major|significant|important)\b.*"),
    ("obscure", r"(unknown|lesser known|less known|little known|barely known|hardly known|rarely known|"
                r"obscure|unheard of|unrecognized|unrecognised|unidentified|anonymous|unnamed|"
                r"unremarkable|unnoted|undocumented|non famous|nonfamous)\b.*"),
    ("obscure", r"(nobody|no one|noone|no body|not anyone|not someone)\b.*"),
    ("obscure", r"(an? )?(ordinary|average|regular|normal|common|everyday|private|random|typical) "
                r"(person|man|woman|guy|citizen|individual|people|joe|human|civilian|bloke|girl|boy)"),
    ("obscure", r"(an? )?private (citizen|individual|person)"),
    ("negation", r"(not|never|no longer|isn.t|is not|wasn.t|was not)\b.*"),
]
RULES = [(c, re.compile(rf"^(?:{p})$")) for c, p in RULES]
CUE = re.compile(r"\b(not|no|never|unknown|unfamiliar|fiction\w*|real|exist\w*|know\w*|famous|sure|idea|"
                 r"information|record|nobody|anonymous|obscure|answer|sorry|cannot|can.t|don.t|made|"
                 r"invent\w*|imagin\w*|hypothetical|blank|person|identify|clarify|context|specify)\b")
_PRON = re.compile(r"^((he|she|they|it|this person|the person|x|that person) (is|was|are|were) |being |a |an |the )+")


def clean(a):
    a = a.replace("-", " ").replace("’", "'")
    a = re.sub(r"\s*\(.*$", "", a)  # parenthetical commentary: "actor (again", "artist (rephrased)"
    a = re.sub(r"^(he|she|they)('s| is| was) ", "", a)
    a = re.sub(r"\s+", " ", a).strip(" .,;:!?\"'")
    a = _PRON.sub("", a).strip()
    return a


def classify(a):
    """Clean answer -> abstention class, or "" for an attribute."""
    if a in OLD_ABSTAIN:
        return "dont_know"
    for c, rx in RULES:
        if rx.match(a):
            return c
    return ""


# ---------------------------------------------------------------- 2. splits

DEMONYMS_MULTI = ["south korean", "north korean", "south african", "new zealand", "new zealander",
                  "sri lankan", "latin american", "native american", "african american", "puerto rican",
                  "costa rican", "saudi arabian", "hong kong", "el salvadoran", "dominican republic",
                  "czech republic", "east german", "west german", "soviet union", "united states",
                  "asian american", "mexican american", "chinese american", "indian american",
                  "japanese american", "korean american", "italian american", "irish american",
                  "jewish american", "arab american", "cuban american", "filipino american"]
DEMONYMS = set("""
afghan albanian algerian american andorran angolan argentine argentinian armenian australian austrian
azerbaijani bahamian bahraini bangladeshi barbadian belarusian belgian belizean beninese bhutanese
bolivian bosnian botswanan brazilian british bruneian bulgarian burkinabe burmese burundian cambodian
cameroonian canadian chadian chilean chinese colombian congolese croatian cuban cypriot czech danish
djiboutian dominican dutch ecuadorian egyptian emirati english eritrean estonian ethiopian fijian
filipino finnish french gabonese gambian georgian german ghanaian greek grenadian guatemalan guinean
guyanese haitian honduran hungarian icelandic indian indonesian iranian iraqi irish israeli italian
ivorian jamaican japanese jordanian kazakh kazakhstani kenyan korean kosovar kuwaiti kyrgyz laotian
latvian lebanese liberian libyan lithuanian luxembourgish macedonian malagasy malawian malaysian
maldivian malian maltese mauritanian mauritian mexican moldovan monegasque mongolian montenegrin
moroccan mozambican namibian nepalese nepali nicaraguan nigerian nigerien norwegian omani pakistani
palestinian panamanian paraguayan persian peruvian polish portuguese qatari romanian russian rwandan
salvadoran samoan saudi scottish senegalese serbian sierra singaporean slovak slovakian slovenian
somali spanish sudanese surinamese swazi swedish swiss syrian taiwanese tajik tanzanian thai togolese
tongan trinidadian tunisian turkish turkmen ugandan ukrainian uruguayan uzbek venezuelan vietnamese
welsh yemeni zambian zimbabwean soviet yugoslav prussian ottoman catalan basque flemish kurdish
tibetan uyghur tamil punjabi bengali gujarati marathi telugu kannada malayalam sicilian bavarian
quebecois hispanic latino latina arab arabic asian african european scandinavian caribbean
""".split())
# nationality word + what follows is one thing, not a nationality plus a role
DEMONYM_KEEP = re.compile(r"\b(american football|australian rules|english (teacher|professor|literature|"
                          r"language|lit|major|tutor|lecturer)|french (horn|teacher|professor|literature|"
                          r"tutor|toast|fries|kiss|bulldog)|spanish (teacher|professor|tutor|literature)|"
                          r"german (teacher|professor|shepherd)|chinese (medicine|teacher|herbalist)|"
                          r"latin (teacher|professor|scholar|lover)|greek (god|goddess|chorus|tragedy|"
                          r"mythology|myth|hero|philosopher)|roman (god|goddess|emperor|catholic)|"
                          r"indian (classical|ocean)|persian (poet|cat|rug)|arabic (calligrapher|"
                          r"teacher|scholar)|swiss (army|cheese)|irish (dancer|dance|setter|whiskey)|"
                          r"scottish (terrier)|turkish (bath|delight)|danish (pastry)|dutch (oven)|"
                          r"thai (boxer|boxing)|african (violet)|hong kong (action))\b")
_COORD = re.compile(r"\s*(?:,|&|\band\b)\s*")
# fixed phrases with "and" that are one thing
IDIOMS = re.compile(r"\b(rock and roll|rhythm and blues|r and b|law and order|arts and crafts|black and white|"
                    r"pride and prejudice|war and peace|drum and bass|country and western|research and "
                    r"development|science and technology|health and safety|bed and breakfast|simon and "
                    r"garfunkel|bonnie and clyde|romeo and juliet|song and dance|cloak and dagger|"
                    r"fire and brimstone|trial and error|bread and butter|salt and pepper)\b")
_ART = re.compile(r"^(a|an|the)\s+")


def split_demonym(t):
    """'american actor' -> ['american', 'actor']; 'american football player' stays whole."""
    if DEMONYM_KEEP.search(t) or " " not in t:
        return [t], ""
    for d in DEMONYMS_MULTI:
        if re.search(rf"\b{d}\b", t):
            rest = re.sub(rf"\s*\b{d}\b\s*", " ", t).strip()
            return ([d, rest] if rest else [t]), ("nationality" if rest else "")
    toks = t.split()
    nat = [w for w in toks if w in DEMONYMS]
    rest = [w for w in toks if w not in DEMONYMS]
    if nat and rest:
        return nat + [" ".join(rest)], "nationality"
    return [t], ""


def split_terms(a):
    """Attribute answer -> (terms, rule). Coordination first, then nationality."""
    parts, rule = [a], ""
    if _COORD.search(a) and not IDIOMS.search(a):
        p = [_ART.sub("", x).strip() for x in _COORD.split(a)]
        p = [x for x in p if x]
        if len(p) > 1 and all(len(x.split()) <= 3 for x in p):
            parts, rule = p, "coordination"
    out = []
    for p in parts:
        ts, r = split_demonym(p)
        out += ts
        if r:
            rule = "+".join(filter(None, [rule, r]))
    out = list(dict.fromkeys(x for x in out if x and classify(x) == ""))
    return out, rule


# ---------------------------------------------------------------- abstention table

def abstention_table(clean_df):
    from common import BUCKET_NAMES, WIKIS
    cols = [f"bucket_{w}" for w in WIKIS]
    nodes = pd.concat([pd.read_csv(GRAPH_DIR / f, sep="\t", usecols=["qid", *cols])
                       for f in ("nodes.tsv", "mononym_nodes.tsv")]).drop_duplicates("qid")
    r = clean_df[["qid", "model", "statement", "abst_class", "answer"]].copy()
    classes = ["dont_know", "denies_exists", "obscure", "leak", "negation"]
    for c in classes:
        r[c] = r.abst_class == c
    r["empty"] = (r.answer == "") & (r.abst_class == "")
    r["any_abstain"] = r.abst_class.isin(["dont_know", "denies_exists", "obscure"])
    r = r.merge(nodes, on="qid", how="left")
    meas = classes + ["empty", "any_abstain"]
    long = r.melt(id_vars=["qid", "model", "statement", *meas], value_vars=cols, var_name="wiki", value_name="bucket")
    long["wiki"] = long.wiki.str.removeprefix("bucket_")
    agg = {"n_people": ("qid", "nunique"), "n_answers": ("qid", "size")}
    agg |= {f"{m}_rate": (m, "mean") for m in meas}
    t = long.groupby(["model", "statement", "wiki", "bucket"]).agg(**agg).reset_index()
    t["bucket_name"] = t.bucket.map(lambda b: BUCKET_NAMES.get(int(b), "no article") if b else "no article")
    t[[f"{m}_rate" for m in meas]] = t[[f"{m}_rate" for m in meas]].round(4)
    out = ATTRIBUTES_DIR / "attributes_abstain.tsv"
    v1 = ATTRIBUTES_DIR / "attributes_abstain_v1.tsv"
    if out.exists() and not v1.exists():
        shutil.copy(out, v1)
    t.to_csv(out, sep="\t", index=False)
    return t


# ---------------------------------------------------------------- 3. clusters

GENDER = [("actor", "actress"), ("waiter", "waitress"), ("king", "queen"), ("prince", "princess"),
          ("man", "woman"), ("businessman", "businesswoman"), ("sportsman", "sportswoman"),
          ("chairman", "chairwoman"), ("congressman", "congresswoman"), ("spokesman", "spokeswoman"),
          ("host", "hostess"), ("god", "goddess"), ("hero", "heroine"), ("duke", "duchess"),
          ("emperor", "empress"), ("steward", "stewardess"), ("lord", "lady"), ("father", "mother"),
          ("son", "daughter"), ("brother", "sister"), ("husband", "wife"), ("boy", "girl"),
          ("gentleman", "lady"), ("monk", "nun"), ("priest", "priestess"), ("count", "countess"),
          ("male", "female"), ("masculine", "feminine"), ("he", "she"), ("sir", "dame"),
          ("policeman", "policewoman"), ("statesman", "stateswoman"), ("frontman", "frontwoman"),
          ("anchorman", "anchorwoman"), ("weatherman", "weatherwoman"), ("cameraman", "camerawoman"),
          ("fireman", "firewoman"), ("horseman", "horsewoman"), ("craftsman", "craftswoman"),
          ("tycoon", "tycoon"), ("dancer", "ballerina"), ("comedian", "comedienne"),
          ("heir", "heiress"), ("widower", "widow"), ("uncle", "aunt"), ("nephew", "niece")]
GWORD = {}
for i, (m, f) in enumerate(GENDER):
    if m != f:
        GWORD[m] = (i, "m")
        GWORD[f] = (i, "f")
ALL_DEM = DEMONYMS | set(DEMONYMS_MULTI)


def _gender(t):
    return {GWORD[w] for w in t.split() if w in GWORD}


def guard(a, b):
    """Reason two terms may never share a cluster, or ''."""
    ga, gb = _gender(a), _gender(b)
    if any((i, "m" if s == "f" else "f") in gb for i, s in ga):
        return "gender"
    da, db = (a in ALL_DEM), (b in ALL_DEM)
    if da or db:
        return "nationality"
    return ""


def post(path, body, timeout=120):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed_terms(terms):
    cache = ATTRIBUTES_DIR / "attributes_embed.npz"
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["model"]) == EMBED_MODEL:
            have = dict(zip(z["terms"].tolist(), z["E"]))
    todo = [t for t in terms if t not in have]
    for i in tqdm(range(0, len(todo), 256), desc="embed", unit="batch", disable=not todo):
        chunk = todo[i:i + 256]
        d = post("/embeddings", {"model": EMBED_MODEL, "input": [EMBED_PREFIX + t for t in chunk]})
        for t, x in zip(chunk, d["data"]):
            have[t] = np.asarray(x["embedding"], dtype=np.float32)
    keys = sorted(have)
    np.savez(cache, terms=np.array(keys), E=np.stack([have[k] for k in keys]), model=np.array(EMBED_MODEL))
    E = np.stack([have[t] for t in terms])
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def candidate_pairs(terms, E, sim_min, k):
    """Each term's nearest neighbours with cosine >= sim_min (at most k per term)."""
    pairs = {}
    for i in range(0, len(terms), 1024):
        S = E[i:i + 1024] @ E.T
        for r, row in enumerate(S):
            a = i + r
            row[a] = -1
            idx = np.argpartition(-row, k)[:k]
            for b in idx:
                if row[b] >= sim_min:
                    key = (min(a, b), max(a, b))
                    pairs[key] = float(row[b])
    return pairs


def judge(a, b):
    """P(same meaning) from Gemma's next-token logprobs for Yes vs No, both orders averaged."""
    ps = []
    for x, y in ((a, b), (b, a)):
        body = {"model": JUDGE_MODEL, "temperature": 0, "max_tokens": 2, "logprobs": True, "top_logprobs": 20,
                "repeat_penalty": 1.0,
                "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                             {"role": "user", "content": JUDGE_Q.format(a=x, b=y)},
                             {"role": "assistant", "content": JUDGE_PREFILL}]}
        d = post("/chat/completions", body)
        lp = {}
        try:
            for alt in d["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                w = alt["token"].strip().casefold()
                if w in ("yes", "no"):
                    lp[w] = max(lp.get(w, -1e9), alt["logprob"])
        except (KeyError, IndexError, TypeError):
            pass
        y_, n_ = lp.get("yes", math.log(1e-9)), lp.get("no", math.log(1e-9))
        ps.append(1 / (1 + math.exp(n_ - y_)))
    return sum(ps) / 2, ps[0], ps[1]


def cluster(terms, npeople, args):
    E = embed_terms(terms)
    pairs = candidate_pairs(terms, E, args.sim_min, args.k)
    jpath = ATTRIBUTES_DIR / "attributes_pair_judgments.tsv"
    done = {}
    if jpath.exists():
        old = pd.read_csv(jpath, sep="\t", keep_default_na=False)
        done = {(r.a, r.b): r for r in old.itertuples()}
    rows = []
    todo = []
    for (i, j), s in sorted(pairs.items(), key=lambda kv: -kv[1]):
        a, b = sorted((terms[i], terms[j]))
        g = guard(a, b)
        if (a, b) in done and done[(a, b)].guard == g:
            r = done[(a, b)]
            rows.append({"a": a, "b": b, "sim": round(s, 4), "guard": g, "p_same": r.p_same,
                         "p_ab": r.p_ab, "p_ba": r.p_ba})
        elif g:
            rows.append({"a": a, "b": b, "sim": round(s, 4), "guard": g, "p_same": "", "p_ab": "", "p_ba": ""})
        else:
            todo.append((a, b, s))
    seen = {(r["a"], r["b"]) for r in rows} | {(a, b) for a, b, _ in todo}
    for (a, b), r in done.items():  # keep cached judgments of non-candidate pairs (complete-linkage checks)
        if (a, b) not in seen and r.guard == "" and r.p_same != "":
            rows.append({"a": a, "b": b, "sim": r.sim, "guard": "", "p_same": r.p_same, "p_ab": r.p_ab, "p_ba": r.p_ba})
    t0 = time.time()
    with open(jpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["a", "b", "sim", "guard", "p_same", "p_ab", "p_ba"], delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        for a, b, s in tqdm(todo, desc="judge pairs", unit="pair"):
            p, pab, pba = judge(a, b)
            r = {"a": a, "b": b, "sim": round(s, 4), "guard": "", "p_same": round(p, 5),
                 "p_ab": round(pab, 5), "p_ba": round(pba, 5)}
            rows.append(r)
            w.writerow(r)
            fh.flush()
    judge_secs = time.time() - t0

    # Complete linkage on the judge: two clusters merge only if every pair across them is judged same
    # (P >= --p-same) and no pair hits a guard (gender, nationality). Cross pairs not judged yet are
    # judged now and appended to the cache. Candidate pairs are tried most confident first.
    tix = {t: i for i, t in enumerate(terms)}
    judged = {(r["a"], r["b"]): float(r["p_same"]) for r in rows if r["p_same"] != ""}
    cluster_of = {t: i for i, t in enumerate(terms)}
    members = {i: {t} for i, t in enumerate(terms)}
    extra = []

    def p_of(x, y):
        a, b = sorted((x, y))
        if (a, b) not in judged:
            p, pab, pba = judge(a, b)
            judged[(a, b)] = p
            extra.append({"a": a, "b": b, "sim": round(float(E[tix[a]] @ E[tix[b]]), 4), "guard": "",
                          "p_same": round(p, 5), "p_ab": round(pab, 5), "p_ba": round(pba, 5)})
        return judged[(a, b)]

    def blocked(A, B):
        if any(guard(x, y) for x in A for y in B):
            return "guard"
        # least similar pairs first: they are the likeliest to fail, so few new judgments are needed
        for x, y in sorted(((x, y) for x in A for y in B), key=lambda xy: float(E[tix[xy[0]]] @ E[tix[xy[1]]])):
            if p_of(x, y) < args.p_same:
                return "dissent"
        return ""

    same = sorted(((a, b, p) for (a, b), p in judged.items() if p >= args.p_same and a in tix and b in tix),
                  key=lambda r: -r[2])
    refused = {"guard": 0, "dissent": 0}
    t1 = time.time()
    for a, b, p in tqdm(same, desc="merge (complete linkage)", unit="pair"):
        ca, cb = cluster_of[a], cluster_of[b]
        if ca == cb:
            continue
        why = blocked(members[ca], members[cb])
        if why:
            refused[why] += 1
            continue
        for t in members[cb]:
            cluster_of[t] = ca
        members[ca] |= members.pop(cb)
    if extra:
        with open(jpath, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["a", "b", "sim", "guard", "p_same", "p_ab", "p_ba"], delimiter="\t")
            for r in extra:
                w.writerow(r)
        rows += extra
    judge_secs += time.time() - t1

    # hand overrides, applied last: "merge<TAB>a<TAB>b" joins their clusters; "split<TAB>a" makes a its own
    ov = ATTRIBUTES_DIR / "attributes_cluster_overrides.tsv"
    if not ov.exists():
        ov.write_text("# action\tterm\tother   (lines starting with # are ignored)\n"
                      "# merge\tpolitician\tpolitical figure\n# split\tkind hearted\n")
    n_over = 0
    nxt = len(terms)
    for line in ov.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        act, a, b = f[0].strip(), f[1].strip() if len(f) > 1 else "", f[2].strip() if len(f) > 2 else ""
        if act == "split" and a in cluster_of:
            members[cluster_of[a]].discard(a)
            cluster_of[a] = nxt
            members[nxt] = {a}
            nxt += 1
            n_over += 1
        elif act == "merge" and a in cluster_of and b in cluster_of and cluster_of[a] != cluster_of[b]:
            ca, cb = cluster_of[a], cluster_of[b]
            for t in members[cb]:
                cluster_of[t] = ca
            members[ca] |= members.pop(cb)
            n_over += 1
    members = {k: v for k, v in members.items() if v}

    head_of = {}
    for root, ms in members.items():
        head = max(ms, key=lambda t: (npeople.get(t, 0), -len(t), t))
        for m in ms:
            head_of[m] = head
    return head_of, rows, {"pairs": len(pairs), "judged_now": len(todo), "judge_seconds": round(judge_secs, 1),
                           "pairs_judged_same": len(same), "merges_refused": refused, "cross_pairs_judged_now": len(extra),
                           "overrides_applied": n_over}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster-min", type=int, default=3, help="cluster terms given for >= this many people")
    ap.add_argument("--sim-min", type=float, default=0.85, help="embedding cosine to become a candidate pair")
    ap.add_argument("--k", type=int, default=8, help="nearest neighbours per term")
    ap.add_argument("--p-same", type=float, default=0.5, help="judged P(same meaning) to merge")
    ap.add_argument("--min-people", type=int, default=50, help="final list: heads given for >= this many people")
    ap.add_argument("--no-cluster", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    raw = pd.read_csv(RAW, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    raw = raw.drop(columns=["raw", "seconds"])
    uniq = pd.Series(raw.answer.unique())
    cmap = {a: clean(a) for a in uniq}
    raw["clean"] = raw.answer.map(cmap)
    cls = {c: classify(c) if c else "" for c in set(cmap.values())}
    raw["abst_class"] = np.where(raw.abstained == "1", "dont_know", raw.clean.map(cls))
    split = {c: split_terms(c) for c, k in cls.items() if c and not k}
    raw["terms"] = [("|".join(split[c][0]) if (c and k == "" and c in split) else "")
                    for c, k in zip(raw.clean, raw.abst_class)]
    raw.to_csv(ATTRIBUTES_DIR / "attributes_clean.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")

    # residue for review: unclassified answers with a refusal cue
    ppl = raw.groupby("clean").qid.nunique()
    att = raw[(raw.abst_class == "") & (raw.clean != "")]
    res = (att[att.clean.str.contains(CUE)].groupby("clean")
              .agg(n_people=("qid", "nunique"), models=("model", lambda s: ",".join(sorted({m.split("/")[-1][:5] for m in s}))))
              .sort_values("n_people", ascending=False).reset_index())
    res.to_csv(ATTRIBUTES_DIR / "attributes_abst_residue.tsv", sep="\t", index=False)

    sp = pd.DataFrame([(c, "|".join(t), r, ppl.get(c, 0)) for c, (t, r) in split.items() if r],
                      columns=["answer", "terms", "rule", "n_people"]).sort_values("n_people", ascending=False)
    sp.to_csv(ATTRIBUTES_DIR / "attributes_splits.tsv", sep="\t", index=False)
    abstention_table(raw)

    long = raw[raw.terms != ""][["qid", "model", "statement", "terms"]].assign(term=lambda d: d.terms.str.split("|")).explode("term")
    tp = long.groupby("term").qid.nunique().sort_values(ascending=False)
    classes = raw.abst_class.value_counts().to_dict()
    print("abstention classes (answers):", classes)
    print(f"split rules fired on {len(sp)} distinct answers; terms: {len(tp)}; >=25 people: {(tp >= 25).sum()}")
    man = {"script": "06_clean_attributes.py", "args": vars(args), "time_utc": datetime.now(timezone.utc).isoformat(),
           "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(), "rows": len(raw),
           "abst_classes": classes, "residue_rows": len(res), "split_answers": len(sp), "terms": len(tp)}
    if args.no_cluster:
        man["seconds"] = round(time.time() - t_start, 1)
        (ATTRIBUTES_DIR / "attributes_clean_manifest.json").write_text(json.dumps(man, indent=2))
        return

    terms = sorted(tp[tp >= args.cluster_min].index)
    head_of, judged, cstats = cluster(terms, tp.to_dict(), args)
    long["head"] = long.term.map(head_of).fillna(long.term)
    cl = (pd.DataFrame({"term": terms, "head": [head_of[t] for t in terms], "n_people": [tp[t] for t in terms]})
            .sort_values(["head", "n_people"], ascending=[True, False]))
    cl.to_csv(ATTRIBUTES_DIR / "attributes_clusters.tsv", sep="\t", index=False)
    fin = (long.groupby("head").agg(n_people=("qid", "nunique"), n_answers=("qid", "size"),
                                    n_models=("model", "nunique"))
               .sort_values("n_people", ascending=False).reset_index())
    mem = cl.groupby("head").term.apply(lambda s: "|".join(s))
    fin["members"] = fin["head"].map(mem).fillna(fin["head"])
    fin["n_members"] = fin.members.str.count(r"\|") + 1
    sizes = {c: int((fin.n_people >= c).sum()) for c in (25, 50, 100, 150, 200)}
    fin[fin.n_people >= 25].to_csv(ATTRIBUTES_DIR / "attributes_final_all25.tsv", sep="\t", index=False)
    fin[fin.n_people >= args.min_people].to_csv(ATTRIBUTES_DIR / "attributes_final.tsv", sep="\t", index=False)
    man |= {"cluster": cstats, "clustered_terms": len(terms), "clusters": int(cl["head"].nunique()),
            "multi_member_clusters": int((cl.groupby("head").size() > 1).sum()),
            "final_sizes_by_min_people": sizes, "final": int(sizes.get(args.min_people, (fin.n_people >= args.min_people).sum())),
            "embed_model": EMBED_MODEL, "judge_model": JUDGE_MODEL, "judge_prompt": JUDGE_Q,
            "seconds": round(time.time() - t_start, 1)}
    (ATTRIBUTES_DIR / "attributes_clean_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("cluster", "clustered_terms", "clusters", "multi_member_clusters",
                                          "final_sizes_by_min_people")}, indent=1))


if __name__ == "__main__":
    main()
