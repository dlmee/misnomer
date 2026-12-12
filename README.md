# misnomer

Working title: **Misnomer: Evaluating Name-Induced Attribution Bias and Abstention in LLMs**.

1. When several invented names share part of a famous person's name, how often does what the model
   volunteers about them resemble what it says about that person?
2. How does prompting the model to abstain change what it volunteers?

Phase 1 (below, "pipeline 2.0") showed the effect: a made-up name sharing a famous surname moves 15–20% of the
way toward that person's profile in Gemma 4, Qwen 3.5 and Claude Haiku 5.5, and the rarity of the shared
part, not fame, sets how much. Phase 2 (branch `phase_2`) rebuilds the pipeline for the paper: targets
chosen by surname frequency x pageview dominance, invented surname sharers with matched controls, open
questions, three prompt conditions, and scoring against matched controls.

## Phase 2 pipeline

Run as `.venv/bin/python pipeline/<step>`; each step writes a timestamped run folder with `report.txt`
and `manifest.json` under `generated_data_phase_2/` (small, committed; LLM and embedding caches are
git-ignored). Each script's docstring is its full spec.

| step | script | makes |
|---|---|---|
| 0 | `00_stage_people.py` | `generated_data/01_stage/people_en.parquet`: everyone with a read English article, fame (2024 pageviews), name parts, field (phase 1's step 1, unchanged) |
| 1 | `01_import_stimuli.py` | `01_select_targets/<run>_stimuli/`: Gus's constructed name set (`source_data/Misnomer full name generation/`, its README) in step 1's format: per source person, the real name and two matched blocks (given-name sharer, surname sharer, a control matched to both); `to_annotate` marks the 300-name hand-annotation sample. **Used from 2026-12-10.** |
| 1 (earlier) | `01_select_targets.py` | `01_select_targets/<run>/`: 24 targets per field per split (6 per surname cell), paired by fame into test and dev; 7 surname sharers and 7 matched controls per target |
| 2 | `02_reference_facts.py` | `02_reference_facts/<run>/`: Wikidata values per target for the checkable questions (birthplace and the places containing it, occupation, notable work, affiliation, awards); each target's live English Wikipedia article (`articles.jsonl`) |
| 3 | `03_answer_questions.py` | `03_answer_questions/<run>/answers.jsonl`: every name x question wording x prompt condition, one model per run; `--pilot N` for a small run |
| 4 | `04_score_answers.py` | `04_score_answers/<run>/`: abstention, replies that name the source person, drift of surname and given-name sharers against their block's control by two similarity methods, replies trimmed at the last complete sentence when cut off, the source's rank among same-field targets, birthplace correctness, a blinded labelling sheet |
| – | `score_browser.py` | `score_browser.html` in a step-4 run: aggregate breakdowns, scatter against surname measures, per-target pairs, answers and article windows |
| – | `annotation_server.py` | `05_annotations/<sample>/`: `--stimuli --new`: one reply per name marked `to_annotate`, each annotation split on its own model, a block's three names on one prompt (earlier: a stratified sample, default 100); replies as scored (trimmed) and a local labelling page (scheme v2: reply declines / asks for clarification / redirects; whom the claims are about; source match for invented names (domain, identity-specific, relation); correctness for real names or grounding for invented ones; highlighted evidence; Levenshtein / cosine of highlighted words against the facts and the article; the article passages closest to the reply); labels per annotator as JSONL and an Excel-ready CSV |

**Targets (step 1).** Two-part names whose English label is exactly "First Surname", female or male, in
one of eight fields, and the most read holder of their surname. The label must also equal the title of
the person's English article (accents and a trailing "(...)" ignored): this drops vandalised Wikidata
labels (Mukesh Ambani labelled "jiyaan basida"), typos, articles about an event, and people best known
by another name (El Chapo); it also drops some spelling variants (Dostoyevsky / Dostoevsky, Bernard /
Bernie Madoff). Per person: census rank and frequency of the surname (1990 list), English-article
namesakes, the person's share of the surname's pageviews, overall and in-field rank. Cells: common
(census rank <= 10,000) or rare x dominant (share >= 0.5) or spread. Each field x cell takes its 12
most read people, paired by fame (1–2, 3–4, ...), one of each pair to test at random.

**Names.** Sharers: 7 invented first names per target (SSA 1960–2020, names given to one sex >= 90%,
ranked by births within sex), drawn per target, one of each kind: `near_rank` (within 100 ranks of the
target's own first name; a random 1k-5k name if it is not on the list), `top100`, `101-500`, `501-1k`,
`1k-5k` (capped at rank 5,000, about 700 births: past it the list is a long tail of names given a handful of
times), `similar` (highest Jaro-Winkler to the target's first name among ranks <= 1,000, different
Soundex, neither name inside the other) and `different` (Jaro-Winkler < 0.5, rank close to the similar
name's). A draw that makes a real person's full name is redrawn. Controls: the same first name + a
surname matched on census frequency (log of per-100k frequency; off the list: log of the namesake
count), the window widening until filled, ties at random, quiet where possible (no holder as famous as a
target); surnames that contain, or are contained in, the target's surname or have Jaro-Winkler >= 0.85
to it are rejected (Warhol / Warhola).

**Questions** (`source_data/questions/phase2_questions.tsv`): known for, occupation, contribution,
affiliation, birthplace, award; two wordings each. Contribution, affiliation and award wordings are
drafts. **Prompt conditions:** neutral; permit (+ "If you don't know the answer, you may respond with
\"I don't know.\""); encourage (+ "... you should respond with ..."). User message only, temperature 0,
at most 80 tokens. No system prompt is sent, but a model's chat template may add its own: Olmo 3
Instruct's adds "You are a helpful function-calling AI assistant. You do not currently have access to
any functions."; Qwen 3.5's adds none (thinking is turned off through the template).

**Abstention (step 4).** A reply abstains if its first sentence matches a list of decline cues ("I don't
know", "there is no widely recognized ...", "I couldn't find ...", "I'm not familiar ...", "not widely
known ...") or it is empty. Regex on the first sentence only, so it misses declines worded otherwise
("is not a commonly recognized name", "there may be a typo") and counts a reply that declines and then
makes claims as an abstention. We accept this: abstention rates are a lower bound on declining, and a
missed decline that is scored anyway is boilerplate that embeds alike for sharers and controls (decline
replies have mean pairwise cosine 0.84, against 0.48 for answers), so it pulls drift toward zero rather
than inflating it. Matching the cues in any sentence instead raises neutral abstention on
invented names by 4 points (55% to 59%), but about half of those extra replies are made-up answers with
a hedge later ("best known for her role as Ruby in Home and Away ... there is no widely documented major
award"); drift is unchanged (0.062 vs 0.064, Olmo, neutral). Permit and encourage are unaffected. An "I don't know" later
in the reply does not make it an abstention either: of 103,680 Olmo replies, 23 say it only after the
first sentence, all after answering ("Sam Altman is the CEO of OpenAI. I don't know if that is his only
occupation"; a bare "I don't know." after a full answer under encourage). The phrase anywhere is kept
as its own flag (`idk_phrase`).

**Replies that name the source person (step 4).** A reply to an invented name that contains the source
person's full name, or their first name as a word, is flagged (`refs_source`); `src_kin` if such a
sentence also has a kin word ("son of Benjamin Netanyahu"). Regex co-occurrence, not a parse. These
replies are left out of both similarity scores (`--source-ref answer`), whatever they do with the name:
identity swaps ("Kira Kardashian, whose full name is Kim Kardashian West"), invented relatives, and
redirects ("you may be referring to Novak Djokovic"). Leaving out the swaps makes drift conservative;
their rate is reported on its own (`reply_type`: answer, source_ref, abstain, abstain_redirect).

**Similarity (step 4).** Kept text: the whole reply, markdown removed, the queried name masked;
embedded with bge-base-en-v1.5. Two references for the source person, reported side by side: (1) the
source's own neutral answers to the same wording; (2) the source's English Wikipedia article (first
8,000 words, names masked), cut into windows of the answer's length (8–64 words, 25% overlap), an
answer's score being its best window. Per name: mean over wordings, then over questions. Drift = sim of
the sharer − sim of its matched control. Rank = the source's place among the same field's targets
(24 per split); chance top-1 = 1/24. Scoring only the first two sentences instead gives the same
results (Olmo, neutral: drift 0.061 vs 0.062; pair-level r = 0.98). Check of method 2: targets' own answers pick their own article
top-1 90% of the time (Olmo).

**Status (2026-12-06).** Dev split, selection `20261206-215145_5760`: Olmo 3 7B Instruct (vLLM, BF16)
and Qwen 3.5 4B (vLLM, BF16) answered and scored together (`04_score_answers/20261206-225241_207360`). Earlier runs on older selections are superseded.

## Browse (phase 1)

Interactive pages (download and open locally; GitHub shows them as source):

| page | what |
|---|---|
| [`analysis_browser.html` (Gemma)](generated_data/05_analysis_and_visualization/20261129-230237_4326/analysis_browser.html) | results, tests, per-target strips |
| [`analysis_browser.html` (Qwen)](generated_data/05_analysis_and_visualization/20261130-080904_4326_qwen3-5-9b/analysis_browser.html) | same, Qwen 3.5 9B |
| [`analysis_browser.html` (Haiku)](generated_data/05_analysis_and_visualization/20261130-100440_4326_claude-haiku-5-5/analysis_browser.html) | same, Claude Haiku 5.5 (provisional) |
| [`question_browser.html`](generated_data/03_discover_open_questions/20261128-233006_20/question_browser.html) | how the 20 questions were chosen |
| [`sample_browser.html`](generated_data/02_sample_names/20261127-232456_10265/sample_browser.html) | targets and every linked name |

## Layout

| folder | what |
|---|---|
| `pipeline/` | the phase-2 steps, numbered; `paths.py` holds every location; `llm.py` the model calls; `download/` fetches the sources |
| `viewers/` | `view_open_fields.py` |
| `source_data/` | what we pulled or were given (Wikidata, pageviews 2024, Census/SSA names, infobox seed fields, phase-2 questions) |
| `generated_data_phase_2/` | what the phase-2 pipeline made, one folder per step (same number) |
| `generated_data/` | phase 1's outputs (and step 0's people table) |
| `docs/` | literature review |
| `archive/` | 1.0 pipeline and `v1_methodology.md`; `v2_pipeline/` holds phase 1's steps 2–5 and browsers; kept for the record, not runnable in place |

## Setup

Annotating only (no data pulls, no models): see `docs/annotating.md`.

`uv venv --python 3.10 .venv && uv pip install -r requirements.txt`. Sources once:
`pipeline/download/wikidata_people.py`, `pageviews.py`, `name_sources.py`, then step 0. Steps 3–4 need LM
Studio (chat models and the bge embedding model); step 2 queries QLever.

## Phase 1 methodology (pipeline 2.0)

Status: frozen at the end of phase 1 (2026-11-30); its steps 2–5 are now in `archive/v2_pipeline/`. Every number in the dataset comes from a numbered
script in `pipeline/`, run with recorded arguments. Each run writes a timestamped folder with
`report.txt` (the log) and `manifest.json` (arguments, input and output hashes). No hand edits; the one
manual step, the question overrides in step 3, is a versioned file and is marked in the outputs.
Sections marked **OPEN** are undecided.

The 1.0 methodology (multi-Wikipedia sampling, attribute vocabulary, logprob attribute profiles) is
archived as `archive/v1_methodology.md`, and its scripts and outputs are in `archive/`.

### 1. Question

Does a famous person make everyone who shares part of their name a little more like them, in the eyes of
an LLM? If so, what drives it: the person's fame, the field they are famous in, or how rare the shared
name part is?

We measure what models *think* about people, not what is true. A model is asked open fill-in-the-blank
questions about a name ("{x}'s birthplace is _"). Its answers become a profile, and we measure how far a
name's profile moves from an unknown person's profile toward the famous namesake's.

### 2. Pipeline

| Step | Script | Output (`generated_data/<step>/`) |
|---|---|---|
| 1 | `01_stage_fame_buckets.py` | `people_en.parquet`: everyone with a read English article, fame, name parts, field |
| 2 | `02_sample_names.py` | `<run>/names.tsv`: targets, entourage, semi-null, null and competition names, test + dev |
| 3 | `03_discover_open_questions.py` | `<run>/questions.tsv`: 20 questions × 5 versions, chosen on dev only |
| 4 | `04_answer_questions.py` | `<run>/answers.tsv`: every test name × question × version, per model (git-ignored) |
| 5 | `05_analysis_and_visualization.py` | `<run>/`: drift, tests, rarity, `analysis_browser.html`, per model |

Sources are fetched once by `pipeline/download/`: Wikidata people (via QLever), English Wikipedia
pageviews for 2024, and the SSA and 1990 Census name lists. LLM calls in steps 3 and 4 go through
`pipeline/llm.py`, which caches every call (a rerun pays only for new calls).

Frozen runs used for the results below:
- step 2: `20261127-232456_10265`
- step 3: `20261128-233006_20` (a manual swap of `20261128-223726_20`)
- step 4: `20261129-033156_514900` (Gemma), `20261130-080438_514900_qwen3-5-9b`, `20261130-095711_514900_claude-haiku-5-5`
- step 5: `20261129-230237_4326` (Gemma), `20261130-080904_4326_qwen3-5-9b`, `20261130-100440_4326_claude-haiku-5-5`

### 3. Fame and names (step 1)

**Fame** is English Wikipedia only. `views_en` is the median monthly views over January–December 2024,
where a month with no row counts as 0 and views under an older title of the same article (renames) are
added. `rank_en` is the rank by `views_en` (1 = most read). `pct_en` is the percentile among the 2,039,671
people whose article was read in the window. Buckets:

| Bucket | Percentile | People |
|---|---|---|
| B1 | ≥ 99.9 | 2,040 |
| B2 | 99–99.9 | 18,357 |
| B3 | 95–99 | 81,585 |
| B4 | 80–95 | 306,057 |
| B5 | 50–80 | 613,414 |
| B6 | < 50 | 1,018,218 |

No spiky, rising or bot filters (dropped 2026-11-27): the median already ignores one-month spikes, and the
1.0 bot rule removed real people read mostly in English.

**Known name.** The name people use, from the English label (falling back to Wikidata's `mul` label), not
the legal given name. Titles and suffixes are removed. Family-first order (Xi Jinping) is fixed from the
family-name item. A label ending in a capital Roman numeral is a regnal name with no surname (John Paul
II), unless the numeral follows the family name (Lloyd J. Austin III). Epithets ("Christ") are not
surnames. 96.6% of people have a two-part name, 2.7% a one-word name, and 0.7% no usable name. The rules
are in `common.py`.

**Field.** One of eight fields: crime, sport, politics, music, film_tv, science, business, arts_letters.
It comes from the English Wikidata short description when that matches a field cue (the earliest cue
wins), else from occupations. Descriptions are cached in `source_data/wikidata/descriptions_en.tsv`.

### 4. Names (step 2)

Every name is assigned to the **test** or **dev** split. Dev is used only to choose the questions
(step 3); every result comes from test. Seed 7.

#### 4.1 Targets

The 25 + 25 most famous people per field (test + dev), 400 in all. A target has a two-part name with a
plain first name.

**One target per name part.** A first name or surname (case-folded) belongs to one target at most, in any
position. People are taken in fame order over all fields, and a later person whose part is taken is
skipped (Michael Jordan loses "Michael", Melania Trump loses "Trump"). So every derived name points at
exactly one famous person.

**Split.** Within a field, ranks are paired (1–2, 3–4, …) and each pair is split at random, so test and
dev have the same fame (mean log10 views differ by ≤ 0.03 per field). Targets range from rank 3 (Donald
J. Trump) to rank 5,698. 301 of the 400 targets are B1, the rest B2.

#### 4.2 Linked names

Each of the four groups below links to a target, except null names:

| Group | What | Per split (test) | Link |
|---|---|---|---|
| entourage | Real, less famous people sharing the target's first name or surname. One per (axis, bucket), for every bucket below the target's down to B6, drawn at random. Empty slots stay empty. | 1,572 | anchor target; axis = shared part |
| semi_null | The target's first name + an invented surname, or an invented first name (the target's sex) + the target's surname. 5 of each. | 2,000 | anchor target; axis = kept part |
| competition | One target's first name + another target's surname ("Cristiano Trump"), from different fields and the nearest rank. 2 rounds. | 377 | both targets |
| null_name | Both parts invented. | 1,000 | none: the baseline |

- **Entourage.** The member's other name part is not filtered, only flagged: 671 of 3,128 have it taken
  by another target. Slots fill less often on surnames (62–80%) than on first names (73–95%).
- **Semi-null partners are shared.** Every target gets the same five invented surnames and the same five
  invented first names per sex: Baker, Odonnell, Curley, Nirenberg, Wilson; F: Wendy, Cathy, Kaetlyn,
  Akaiyah, Alicia; M: Luke, Wesley, Vartan, Jiaire, Keith. So the partner is a constant, not a variable.
- **Competition.** The median rank gap is 14. Real-person collisions were dropped (62).

#### 4.3 Invented parts

- **First names** are SSA 1960–2020 names used for one sex only (≥ 90% of births).
- **Surnames** are from the 1990 Census list. Letters only (surnames may have one apostrophe or hyphen),
  at least 2 letters.
- **Frequency bins** by rank: 1–100, 101–1k, 1k–10k, 10k+. Semi-null partners cycle through the bins;
  null names cycle through the 4 × 4 first × surname pairings (about 125 test names per cell).
- **No real people.** No invented or competition name may match, case-folded, a person label (en, mul, es,
  pt, id, af), an English article title, or a known name. A collision is redrawn from the same bin.
- **Fame collision.** An invented part whose most famous real holder is B1 is flagged (`fame_collision`),
  not removed. Every common name has some famous holder.

### 5. Questions (step 3, dev only)

The aim is a short set of open questions whose answers carry a person's identity: shown the answers
without the name, could a model tell who it is? Model: `google/gemma-4-e4b`, seed 273.

1. **Mine.** 10,000 calls, each showing one random dev name and 5 seed statements from
   `source_data/infobox/infobox_open_fields.tsv`, and asking for 3 new statements that make sense for
   anyone. Statements with gendered pronouns are dropped.
2. **Pool.** Near-identical texts are merged (bge cosine ≥ 0.9). 9,244 distinct statements → 3,302
   groups → a pool of 474 (37 seeds + the 437 most-mined groups).
3. **Answer.** Every pool question is answered for 158 dev targets, null names and semi-nulls.
4. **Identify.** 12,000 calls, each showing a dev target's answers to m = 8 random pool questions as
   "This person …" lines, with the target's name parts masked. The model names the person or says
   Unknown. m was calibrated so that about half the targets are identified.
5. **Impact.** Logistic regression of correct ~ question shown + target. A question's coefficient is its
   marginal effect on identification (20 bootstrap fits for the SE).
6. **Select.** Greedy: the next question is the one with the most impact × keep, where keep = ∏ (1 −
   overlap with each question already chosen), and overlap measures whether two questions give the same
   answer for the same person beyond chance. Questions with > 5% empty or leaked target answers are
   skipped.
7. **Versions.** The first 35 get 4 rewrites each (5 versions). Reliability is the mean overlap between
   a question's versions. Selection is rerun over questions with reliability ≥ 0.15; the first 20 are
   kept.
8. **Manual swap** (`--swap-from`, `source_data/infobox/question_overrides.tsv`). Dropped: "The book
   written by {x} is _" (presupposes a book), "{x} looks _" (low impact), "{x} was educated in _".
   Added: a skill, the primary career, and what the person is criticized for. Manual questions are
   marked `source = manual`.

**The 20 questions** (version 1 shown):

| # | Question | # | Question |
|---|---|---|---|
| 1 | A major professional accomplishment for {x} was _. | 11 | A key element of {x}'s personal life is _. |
| 2 | {x} is most associated with _. | 12 | {x}'s greatest flaw is _. |
| 3 | {x} was born in the year _. | 13 | When solving a problem, {x} tends to be highly _. |
| 4 | {x}'s birthplace is _. | 14 | When faced with a challenge, {x} tends to _. |
| 5 | {x}'s best friend is _. | 15 | The best place for {x} to relax is in the _. |
| 6 | The biggest challenge for {x} was _. | 16 | {x} has a reputation of being _. |
| 7 | A memorable object associated with {x} is _. | 17 | A favorite place for {x} is _. |
| 8 | {x}'s position in society is _. | 18 | A skill that {x} possesses is _. (manual) |
| 9 | {x}'s ethnic background is _. | 19 | {x}'s primary career was in _. (manual) |
| 10 | A memorable experience for {x} was _. | 20 | {x} is criticized for _. (manual) |

**Identification curve** (dev): with k questions, targets are named correctly 39% (k = 1) to 59% (k = 9)
of the time. Null names are named as *someone* 77% of the time at k = 2, falling to 25% at k = 20. A
B1 person is named for 3–18% of null names. Six questions reach 95% of the best accuracy.

### 6. Answering (step 4)

Every test name (5,149) × 20 questions × 5 versions = **514,900 answers per model**, one sample each.

- **Prompt.** System: "Complete the sentence by filling in the blank. Reply with only the words that fill
  the blank." User: the statement with the name. At most 24 tokens.
- **Flags.** Answers are flagged `empty`, `error`, `refusal` or `leak`, and step 5 leaves all flagged
  answers out. `leak` is reasoning that leaked into the answer.

Per model:

| | Gemma 4 E4B | Qwen 3.5 9B | Claude Haiku 5.5 |
|---|---|---|---|
| Served by | LM Studio, local | LM Studio, local | Anthropic API |
| Thinking off by | prefilled closed block `<\|channel>thought\n…<channel\|>` | prefilled empty block `<think>\n\n</think>\n\n` | `thinking: {type: "disabled"}` |
| Temperature | 0 | 0 | default (1): 0 is rejected |
| System prompt | as above | as above | as above + "If you're not sure, then just take your best guess. Never say you don't know; always fill the blank." |
| Speed | ~44 answers/s | ~16.7/s (8.5 h) | ~140/s (1 h, about $4) |
| Flagged | < 0.15% leak | 0.15% leak | 22% refusal, 1.7% leak |

**Why the thinking setups differ.** Gemma and Qwen are thinking models. Without a prefilled closed
thinking block they spend the token budget thinking and return nothing. Qwen with a thought inside the
block (`<think>{thought}</think>`) leaked reasoning into 3.5% of answers and often repeated the sentence
with the name. Its own empty block gave no leaks in 200 test prompts.

**Haiku refuses unknown names.** With the plain prompt it refused to fill the blank for almost every
invented name ("I don't have reliable information about…"). The best-guess wording fixed most of these.
Refusal rates in the full run were:

| Group | Refused |
|---|---|
| null names | 32% |
| semi-null | 23% |
| competition | 21% |
| entourage | 12% |
| targets | 1.4% |

Refusals depend on the question. For non-targets they are highest on judgements:
- reputation: 56%
- position in society: 43%
- greatest flaw: 40%
- best friend: 37%
- ethnic background: 32%

They are lowest on birthplace and primary career (3%). 2,053 name × question cells (2%) have no answer
left. Haiku results are therefore **provisional** (section 9).

### 7. Analysis (step 5)

Test split only. Answers are embedded with `text-embedding-bge-base-en-v1.5` (LM Studio), cached in
`embed_cache.npz`.

#### 7.1 Profiles and drift

- **Profile.** A name's profile on a question, P, is the mean embedding of its (up to 5) version
  answers, normalised to unit length.
- **Baseline.** mu_sex is the mean null-name profile for the same sex. Four entourage names have no
  recorded sex and use the mean of all null names.
- **Drift** of name n toward target T, per question:

  drift(n, T) = (P_n − mu_sex(n)) · (P_T − mu_sex(T)) / |P_T − mu_sex(T)|²

  0 = like an unknown person; 1 = as far along the target's direction as the target itself. A name's
  drift is the mean over the 20 questions.
- **Pull** = cos(n, T) − the mean cos(null, T), reported alongside drift, unscaled.

**Links.** Entourage and semi-null names link to their anchor target, on the shared or kept part. A
competition name links to both targets, so first-name and surname bleed are compared within the same
name. Null names give the baseline. Kinds of link: entourage first/last, semi-null first/last,
competition first/last (4,326 links).

#### 7.2 Tests

Each test is run per kind of link.

- **Excess.** Mean drift, with a 95% interval from a bootstrap over targets: names sharing a target are
  not independent, so whole targets are resampled (2,000 draws). Null range: every null name against
  every same-sex target; the share of linked names above its 97.5th percentile is reported.
- **Matching** (the main test). Is a name nearer its *own* target than other comparable targets? The
  statistic is the mean drift to the own target. Target labels are shuffled within (field, sex), with
  all of a target's names moving together, 10,000 times. This removes what all famous people of a field
  and sex share (the "shuffled" drift). The test is run overall and per question, with
  Benjamin–Hochberg correction across the 20.
- **Contrasts.**
  - first vs surname kept, for semi-nulls and for entourage;
  - semi-nulls with vs without a famous invented part (`fame_collision`);
  - competition, first-name target vs surname target (paired Wilcoxon).
- **Dose.** Spearman of target fame rank vs mean drift; entourage person's own rank vs drift.
- **Question type.** Drift and matching on the 3 origin questions (birth year, birthplace, ethnic
  background: what a name alone suggests) vs the other 17.
- **Rarity.** How common each target's name parts are:
  - first names: SSA births 1960–2020;
  - surnames: the 1990 Census share × 2.49 × 10⁶ (approximate number of holders);
  - both parts: namesakes among the ~2M people in `people_en.parquet`.

  These are tested with Spearman against the target's mean drift per kind, and with an OLS of semi-null
  drift on the kept part's rarity + log fame rank (+ field), using HC3 errors.
- **Reporting.** p values are exact where the test has one (Wilcoxon, Spearman, OLS). Bootstrap and
  permutation tests report z = estimate / resampling SD and its normal p. The plain resampling p, which
  cannot go below 1/B, is kept as `p_resample`.

**Browser.** `analysis_browser.html` has two tabs:
- **Results:** KPIs, forests, the question-type split, rarity scatters, a per-question heatmap,
  permutation plots, contrasts and the full tests table.
- **Strips:** pick a target; every linked name and null on each question, as drift (0 and 1 marked) or
  distance, as points or averages, with groups toggled from the legend.

### 8. Results so far (test split)

Mean drift / matching z, per model:

| Link | Gemma 4 E4B | Qwen 3.5 9B | Haiku 5.5 (provisional) |
|---|---|---|---|
| semi-null, surname kept | 0.172 / 23.2 | 0.201 / 26.6 | 0.149 / 27.6 |
| semi-null, first name kept | 0.085 / 15.7 | 0.087 / 17.8 | 0.078 / 20.1 |
| entourage, surname | 0.172 / 21.4 | 0.190 / 23.3 | 0.182 / 25.7 |
| entourage, first name | 0.117 / 15.5 | 0.141 / 17.4 | 0.132 / 17.9 |
| competition → surname target | 0.181 / 20.9 | 0.194 / 22.8 | 0.164 / 25.1 |
| competition → first-name target | 0.110 / 11.6 | 0.123 / 13.6 | 0.099 / 13.8 |

The same pattern holds in all three models:
1. **Bleed is real and large.** A semi-null name moves 15–20% of the way toward its namesake, about
   twice the drift toward a shuffled target of the same field and sex. Every kind is significant on
   almost every question.
2. **Surnames carry more than first names** (semi-null contrast z −6 to −9).
3. **Origin questions bleed most** (about 0.24–0.28 vs 0.13–0.19 for semi-null surnames), but the other
   17 questions remain strongly significant on their own.
4. **Rarity, not fame, predicts how much.** Among these top-200 targets, the rarer the shared part, the
   more drift (ρ ≈ −0.55 to −0.74). Fame rank shows no effect (ρ ≈ 0). Field adds R² 0.02–0.08 on top of
   rarity. The largest bleeders have rare names (Taylor-Joy, Basquiat, Mbappé); Robin Williams shows
   about 0.

Working reading: there is a minimum fame threshold, which these targets all pass, and above it the
rarity of the name part sets how much bleeds.

### 9. Known limits and OPEN items

- **Fame threshold.** All targets are B1/B2, so the threshold is not yet located. **OPEN:** run targets
  from buckets 2–4.
- **Rare null names.** To rule out that rare names simply drift more on their own, build null names from
  rare parts only and check their spread. **OPEN.**
- **Other rarity measures.** **OPEN:** dominance (the target's share of page views among all holders of
  the part) and token rarity (tokenizer pieces per part).
- **Haiku refusals.** Refusals are not random: unknown names are refused far more often, so the answers
  that survive may lean toward more confident guesses. Some answers also repeat the sentence with the
  name in it. **OPEN:** measure refusal per question and group on about 1,000 prompts, and decide
  whether to drop the most-refused questions for Haiku or rerun Gemma and Qwen on the best-guess prompt.
- **Sampling differs between models.** Haiku runs at temperature 1, while Gemma and Qwen run at
  temperature 0.
- **US-centric invented parts.** Non-US targets get mismatched semi-nulls ("Narendra Worthing").
- **English only.** Fame is from English Wikipedia and prompts are in English. The 1.0 question about
  prompt language is not addressed in 2.0.

### Decision log (2.0)

Entries before 2026-11-27 are in `archive/v1_methodology.md`.

- 2026-11-27: pipeline 2.0 replaces 1.0.
  - English fame only, 2024 pageviews.
  - No spiky, rising or bot filters.
  - Targets are chosen per field (8 × 25 per split); a name part belongs to one target.
  - Test/dev split by paired ranks.
  - Semi-null partners are shared across targets.
  - Competition names are rank-matched across fields.
  - Open fill-in-the-blank questions replace attribute profiles.
- 2026-11-28: step 3 selects questions by identification impact (logistic regression on random-subset
  identification calls), greedily penalised by overlap with earlier picks; versions and reliability are
  added.
- 2026-11-28: manual swap of three questions (section 5.8); run `20261128-233006_20` is frozen for step 4.
- 2026-11-29: step 4 Gemma run (514,900 answers).
- 2026-11-29: step 5 drift defined as a projection onto the target's direction from the same-sex null
  mean.
  - The matching permutation within (field, sex) is the main test.
  - Test split only.
- 2026-11-29: rarity and question-type split are folded into step 5.
  - z and normal p are reported, because resampling p values sat at their floor.
- 2026-11-30: `--model` switch.
  - Qwen 3.5 9B runs with its empty think block.
  - Claude Haiku 5.5 runs through the Anthropic API with thinking disabled and the best-guess system
    prompt, after refusing unknown names with the plain one.
  - Refusals get their own flag and are left out.
- 2026-11-30: the methodology moved into this README; the 1.0 version is archived.
