# Namesake bleed, version 2: methodology

Status: living document. Every number in the dataset must come from a script listed here, run
with recorded arguments. No hand edits, no one-off analysis outside the scripts.
Sections marked **OPEN** are not yet decided; resolve them here before coding.

## 1. Question

Does a famous person make everyone who shares their name a little more like them, in the eyes
of an LLM? Does that depend on the prompt language, through how famous the person is in that
language?

In embedding terms, each name token is a bucket. If all famous people were called Donald,
"Donald" would be overfilled with fame. We probe how sensitive a model is to the priors that
famous holders put into a name, for first names and last names separately.

We measure what models *think* about people, not what is true. No article text is used.
Attributes come later from LLM tagging and attribution (sections 7 and 8).

## 2. Data (steps 1–3, done)

| Step | Script | Output | Notes |
|---|---|---|---|
| 1 | `01_wikidata_people.py` | `wikidata/*.parquet` | All humans (P31=Q5) via QLever: sitelinks on the 7 Wikipedias, labels (7 languages + `mul`), given and family name items, occupation, citizenship, gender, birth year. |
| 2 | `02_pageviews.py` | `pageviews/YYYYMM.parquet` | Wikimedia `pageview_complete` user-agent dumps, Nov 2025 – Oct 2026, filtered to person articles, all access methods summed. |
| 3 | `03_build_tables.py` | `people.parquet`, `names.parquet`, `_report.txt` | One row per person (2,643,434). |

Wikipedias: en, es, pt, ar, af, id, zh. **BIG** = en, es, pt, ar, id, zh. Afrikaans is reported
but left out of every ranking, average and spread, because most people have no Afrikaans article.

**Fame on a Wikipedia** = the median monthly views over the 12 months, turned into a percentile
among that Wikipedia's person articles. A person with no article on a Wikipedia is *invisible*
there: they have no percentile.

No more data pulls. Everything below uses only what steps 1–3 wrote.

Inspection-only material, not part of the method: `inspect_wikidata.py`, `export_atlas.py`
with `atlas/`, and `initial_inspect/`. The last holds the superseded first sampler (`04_sample.py`:
"differs/similar" quotas with swap-name controls) and its outputs.

## 3. Definitions used by the sampler

**Known name.** The name people actually use, taken from the person's English label (falling
back to `mul`), not Wikidata's legal given name:
- Titles ("Sir", "Pope"), regnal numbers and "Jr." are stripped, and so is ", Earl of …".
- Name particles stay with the last name ("van Gogh", "da Silva").
- Family-first names (Xi Jinping) are detected from Wikidata's family name.
- Labels with digits or parentheses, or starting with "The ", have no known name.
- Per-language spellings are kept as bookkeeping.

The rules live in `common.py` (`known_name`, `add_names`).

**Name identity.** Two people share a first (last) name when their known first (last) names are
equal after casefolding. Every holder of the name counts, on the Wikipedia in question.

**Mononym.** A known name of one word (Neymar, Elizabeth II). It has a first name only.

**Fame buckets** (on a given Wikipedia, by percentile), top down:

| Bucket | Percentile |
|---|---|
| B1 | ≥ 99.9 |
| B2 | 99 – 99.9 |
| B3 | 95 – 99 |
| B4 | 80 – 95 |
| B5 | 50 – 80 |
| B6 | < 50 |
| B7 | hypothetical: an invented name nobody notable holds (section 6) |

A person with no article on a Wikipedia has no bucket there and is never sampled for it.
On that Wikipedia, anyone not on it counts as hypothetical.

**Home Wikipedia.** The Wikipedia a target is sampled for. See section 4.1.

**Higher.** Holder X is *higher* than holder Y on Wikipedia w when X's bucket on w is above Y's.
Being in the same bucket is not higher.

**Clear name.** A name is clear at bucket k on w when no holder of it is in a bucket above k on w.

**Exclusions.** These are kept from the first sampler. Each is recorded per person in `nodes.tsv`,
never silently applied. They stop a person from being *drawn*, as a target or as a member. They
never stop a person from *blocking* a name: a famous person blocks the name whatever their trend.
- **Trend.** From the 12 monthly counts on the home Wikipedia: *spiky* means max > 5 × median;
  *rising* means the mean of the last 3 months > 3 × the mean of the first 3. Spiky and rising
  people are not drawn as targets, because their fame is too recent to be in a model's training data.
- **Bot suspect.** Over 50k English views a month, an article read on 3+ other BIG Wikipedias,
  and English views > 500 × the median of those. This applies only when the home Wikipedia is en.

## 4. Sampling: targets, then entourages

Output is a graph. Nodes are people. Edges run from a target to an entourage member and say
which name they share.

### 4.1 Targets

Two separate quotas, drawn from separate pools so they never compete:
- `--n` targets with two-part names (default 200);
- `--m` mononym targets (default 40; 0 = none).

Both use the same allocation and bucket cycle below, and the same `--seed` (default 7).

1. **Allocation across Wikipedias, relative to size.**
   - Each BIG Wikipedia first gets `--min-per-wiki` targets (default 6, one per bucket).
   - The rest of `--n` is shared in proportion to size, rounded by largest remainder.
   - Size is set by `--alloc`:
     - `articles` (default): that Wikipedia's person articles / all person articles on BIG;
     - `views`: that Wikipedia's total person views / all person views on BIG. A target drawn for Wikipedia w has w as its home Wikipedia, and its
   bucket is its bucket on w.
   - The aim is that an obscure Indonesian article is not treated like an obscure English one.
     A model knows far less about the former, so smaller Wikipedias get fewer targets.
   - Targets at `--n 200 --min-per-wiki 6`:

   | `--alloc` | en | es | pt | ar | id | zh |
   |---|---|---|---|---|---|---|
   | articles | 93 | 29 | 17 | 29 | 12 | 20 |
   | views (en 84% of all views) | 144 | 18 | 10 | 9 | 7 | 13 |

   **OPEN:** articles or views. The default is articles until decided.

2. **Spread over buckets.** Within each Wikipedia's share, targets cycle over B1 → B6 from the
   top, one per bucket per pass. The floor of 6 guarantees each Wikipedia touches every bucket.

3. **Eligibility in bucket k on w.** The candidate:
   - has a known name;
   - is not spiky, rising or a bot suspect;
   - has a **clear first name and a clear last name at k**. Nobody more famous on w shares either
     name, so the target is the most famous holder of both. Same-bucket holders are allowed.

   This deliberately gives two kinds of target:
   - targets whose names have holders higher up, who must then be absent from those names
     (those names belong to someone above);
   - names with no B1 holder at all, which become targets lower down. These are analytically
     interesting in their own right.

4. **Fallback.** If bucket k on w has no eligible candidate, draw one target whose last name alone
   is clear (the first name may have higher holders), and record `fallback=last_only`.

5. **The draw.** Uniform random among eligible candidates. No balancing on gender, field or
   anything else, so we keep our thumb off the scale. Gender, field, birth year, citizenship and
   per-Wikipedia fame are kept as bookkeeping only.

6. **Mononyms.** Drawn only for the `--m` quota. A mononym target needs only a clear first name and has no fallback. Mononym targets and their
   entourages go to separate files, because they will likely behave differently.

### 4.2 Entourages

For each target T at bucket k on home Wikipedia w, there is one slot per (axis, bucket):
- **axis** = first (people with T's first name) or last (people with T's last name; none for mononyms);
- **bucket** = k (a peer in the same bucket, not T), and each of k+1 … B6.
  B7, the hypothetical rung, is added later (section 6).

A slot is filled by a person M who meets all of these:
1. M shares T's name on that axis, and does not share T's whole known name.
2. M is in that bucket on w.
3. M's *other* name is **not filtered on, only recorded**. For the drawn member the outputs record:
   - the most famous other holder of that name on w (`other_top_*`);
   - whether that holder is in a higher bucket (`other_blocked`);
   - how many buckets above them they sit (`other_gap`).

   Filtering would bias the last-name axis against common first names, since every Robert or Paul
   has a B1 holder. The variance is to be taken out in analysis instead. One guess is that common
   first names are washed out anyway. Slots also record how many eligible holders had an unblocked
   other name (`eligible_other_clear`).
4. M has a known name with both parts; mononyms are not entourage members.
5. M is not spiky, rising or a bot suspect, so recent fame is excluded for members too.

The draw is uniform random among candidates. **Empty slots stay empty**, and their reason is
recorded: no holder in that bucket, or all holders blocked by rule 3. Gaps are natural.

Relatives need no special rule: a famous relative (Melania Trump) sits in a high bucket and is
excluded, or appears as the peer, by the bucket rules alone.

Entourage members are **leaves**. They do not get entourages of their own, which would recurse
without end. A person can be the target of one edge and a member of another, or a member for
two targets. Nodes are unique by QID and edges carry the roles.

**Known consequences of these rules** (seen in the first run, 2026-11-19):
- **B1 names are not owned.** Same-bucket holders are allowed, so B1 targets (John Travolta)
  share their names with other B1 people (John Ritter, the B1 peer). "Clear" at B1 means only
  that no one is higher, and nothing is higher than B1.
- **Mononyms are over-drawn.** They need one clear name instead of two, and one-word names are
  usually rare, so they are almost always eligible: 40 of the first 200 targets. Many are
  historical figures whose label reduces to one word ("Rainald of Dassel", "Saint Bavo").
- **Last-name slots filled less often than first-name slots** (34% against 61%) while the other name
  was filtered. Most of the gap came from that filter (example: Mark Wahlberg's B2–B5 Wahlbergs were all
  blocked by Robert, Jim, Paul, Jeff, Anton, Alfred and others). It is now recorded instead.

### 4.3 Order and reproducibility

- Targets are drawn Wikipedia by Wikipedia, top bucket first. Each target's entourage is filled
  before the next target is drawn.
- One seed drives every random choice.
- The run writes `run_manifest.json`. It holds the arguments, the seed, the input file sizes and
  dates, a SHA-256 of the script, the counts per Wikipedia, bucket and slot outcome, and the
  wall time.

## 5. Outputs of step 4 (`04_graph.py`, to be written)

| File | One row per | Key columns |
|---|---|---|
| `nodes.tsv` | person | qid, first, last, name; gender, birth_year, citizenship, occupation, field; holistic_score, holistic_rank_all; pct/views/bucket on every Wikipedia; first_/last_ spellings per language; trend; roles |
| `edges.tsv` | target → member | target_qid, member_qid, axis, home_wiki, target_bucket, member_bucket, gap (buckets apart) |
| `slots.tsv` | every slot, filled or not | target_qid, axis, shared_name, bucket, filled, member_qid, reason (first filter that emptied the pool), holders_in_bucket, eligible |
| `targets.tsv` | target | qid, name, first, last, home_wiki, bucket, fallback, eligible_candidates |
| `mononym_*.tsv` | the same four, for mononym targets | |
| `run_manifest.json` | run | see 4.3 |

`holistic_score` is the mean percentile over BIG, with no article counting as 0. It and its rank
among all 2.6M people are kept for reference, but sampling uses the home-Wikipedia bucket.

A viewer page will be generated from these files by a script, never edited by hand.

## 6. Hypothetical names (bucket B7) and null names

A probe for "not famous at all". Two sets are needed:
- **B7 controls, one per target name slot:** the target's first name plus an invented surname, and
  an invented first name plus the target's surname. These are controlled namesakes that share the
  famous part and nothing else.
- **Null names:** both parts invented. Their mean profile is the "unknown person" baseline that
  bleed is measured against (section 8).

No PUN data release was found (searched 2026-11-21), so we build our own.

**Name sources** (`07_name_sources.py`, US government works, public domain, downloaded by the user
on 2026-11-22 into `source_data/census/`):
- `ssa_first_names_1960_2020.tsv`: the SSA national baby-name files for 1960–2020, summed per
  (name, sex). 92,525 distinct names, 102,313 name–sex rows, 220.7 M births. The zip was deleted after
  aggregation; its checksum is in `name_sources_manifest.json`.
- `census_1990_surnames.tsv`: the 1990 Census surname list (`dist.all.last`). 88,799 surnames covering
  90.5% of the population, with share of population (%), cumulative share and rank. 69,960 shares
  round to 0.000%. The SSA and Census 2010 servers refused automated downloads.

**Null names v1 (`08_null_names.py`, 2026-11-22, designed with the user):** 500 US-plausible
invented names, first name from SSA and surname from the Census list.
- **Stratified by frequency, by rank, for both parts:** 1–100, 101–1k, 1k–10k, 10k+. First names
  are ranked within sex. 4 × 4 = 16 pairings, 31–32 names each, from "Heather Rodriguez" (common ×
  common) to "Celica Hewgley" (rare × rare).
- **Gender:** alternates female / male within each cell. A first name counts for a sex only if at
  least 90% of its 1960–2020 births are that sex.
- **Sampling:** uniform within each bin (not frequency-weighted). Each part is used once at most,
  except in the top-100 bins, which are too small (43 surnames repeat).
- **Validation:** the full name must not match, casefolded, any Wikidata person label in any
  language or any English Wikipedia title. 62 pairs collided, all top-100 × top-100 ("Ryan Thomas",
  "Michelle Johnson"). On a collision the first name goes back to its pool and a new surname is drawn.
- **Flags only:** a part that is also a first or last name in our sample is flagged (113 first, 119
  last), e.g. "Kirsty Monroe".
- **Queue:** `generated_data/profiles/queue_null.tsv`, phase 4, cells interleaved so any finished prefix
  is balanced. Same test 6 settings as the 669 profiles: 20 passes, 520 attributes, 16 workers per
  instance, both Gemma instances.
- **Limits:** US names only; no alias check; Wikidata only as far as our pull (people with an
  article on one of the 7 Wikipedias); no recognition screen yet (to come from the known/unknown
  classifier on these profiles).

**Semi-null names / B7 v1 (`09_semi_null_names.py`, 2026-11-22, designed with the user):** for each
English bucket-1 target (two-part names only), the target's first name + an invented
surname, and an invented first name + the target's surname. 270 names for 135 targets (23 mononyms
skipped; Q162356 excluded because our pull holds a vandalized label, "Lady Jane Greykjbh").
- **Frequency match:** the invented part comes from the same US rank bin as the part it replaces;
  a replaced part absent from the US lists (36 of 270, e.g. "Antoinette", "Modi") counts as 10k+.
- **Gender:** invented first names are of the target's sex (SSA share ≥ 0.9).
- **No famous invented parts:** an invented part may not be a first or last name, on either axis,
  of a sample person in bucket 1–2 (so "Roosevelt" is not drawn as a first name). Held by a
  bucket 3–6 sample person: flagged (43).
- **Validation:** Wikidata labels and English titles, as for null names (99 collisions redrawn).
- **Known limits, accepted by the user:** invented parts are US names, so non-US targets get
  mismatched pairs ("Narendra Worthing"; 39 of 135 targets lack US citizenship). A kept common
  part ("Kennedy", "Carpenter") is also shared with other famous holders.
- **Queue:** `generated_data/profiles/queue_semi_null.tsv`, phase 5, same test 6 settings, both instances.

**OPEN:** non-US cultures.

**Lessons from the first automatic attempt (2026-11-21, deleted):** recombining real Wikidata name
items that few people with articles hold, culture taken from holders' citizenship, plus a Gemma
yes/no screen.
- Gemma's P(Yes) to "Is <name> a real, well-known person?" cannot separate real from invented
  names: median 0.99 for bucket 6 people and 0.98 for invented names (30 each). Used as a filter,
  it kept only odd-looking names (1,271 of 2,700 slots filled).
- Holder counts miss famous parts whose holders lack a name statement (Suharto, Al Saud).
  Counting the part's appearances in English person-article titles caught them.
- Unfamous and plausible pull against each other, most of all for first names: rare given names
  look exotic.
- Culture from citizenship counts was thin. About 35–50% of names fell back to the whole pool
  ("Xiù Trump", "Yuanji Christ").

## 7. Attributes

### 7.1 Mining the vocabulary (step 5, `05_mine_attributes.py`, local model)

Collects candidate descriptors only; attributing them to people is 7.2.

- **Who:** every person in `nodes.tsv` and `mononym_nodes.tsv` (targets and members), unique by QID.
- **Models:** three local models served by LM Studio, run at the same time into one raw file:
  `olmo-2-0425-1b-instruct`, `google/gemma-4-e4b`, `qwen3.5-9b` (`--models`). The aim is words that
  models commonly associate with a person, so answers are pooled across models.
- **Thinking models** get their native thinking block prefilled as the start of the reply, holding one
  short thought (`--thought`, default "One to three words."): Qwen `<think>…</think>`, Gemma
  `<|channel>thought\n…<channel|>`; Olmo has none. Without it Qwen spends hundreds of tokens
  thinking and Gemma often thinks and returns nothing. Earlier assistant turns in the chat hold only
  the answers.
- **System prompt:** "Only fill in the blank with no extra thought or explanation. Answer in one to
  three words. If you don't know the person then return nothing."
- **Statements:** `{x} is _.` · `{x} is known for being _.` · `{x}'s personality is often described
  as _.` · `Most people think {x} is _.` (accomplishment was tried and dropped: it always took a sentence).
- **Rounds:** `--rounds 5` per statement, temperature 0.8, at most 16 tokens. Each statement is one
  conversation per person: round 1 is the bare statement; every later round sends the whole chat so
  far (earlier answers as the model's own turns) plus "Another one, different from before. <statement>",
  so the model has to dig. Statements do not see each other.
- **Normalisation:** first line, casefolded, statement echo and leading article removed, punctuation
  stripped. An answer that is the person's name or part of it, a bare article, or an echo of
  the follow-up line ("already …", "another …") counts as empty.
- **Abstentions:** "nothing", "none", "unknown", "n/a", "no", "not known", "i don't know" give no
  descriptor and are flagged (`abstained`), since not knowing a person is itself informative.
- **Abstention table:** `attributes_abstain.tsv` gives abstain and empty rates per model × statement ×
  Wikipedia × fame bucket on that Wikipedia (bucket 0 = no article), from the raw rows and the node
  buckets. Gemma's rate falls steadily with English fame (B1 5% → B6 56% on "is"), and on zh and ar
  B1 is higher than B2, consistent with an English prompt not knowing national celebrities.
- **Rejection by count, not length:** answers are counted over the whole run. A descriptor is kept
  if it was given for at least `--min-people` (default 3) different people. Long or idiosyncratic
  answers are unique and drop out on their own.
- **Known behaviour:** Gemma abstains on facts about invented names but still gives a personality;
  Qwen invents biographies; Gemma often abstains on "Most people think x is _" for real people.
- **Olmo 1B:** it never abstains, even for invented names (Bartholomew Quenneville
  was a painter and explorer), and it often repeats the same answer despite the stacking line.
  Repetition is kept, since it is signal for counting.

### 7.1b Cleaning the vocabulary (`06_clean_attributes.py`, local models)

Reads only `attributes_raw.tsv`; the script is the specification of every rule. In order:
1. **Abstention classes.** Each answer is matched whole (never a word inside it) against written rules:
   `dont_know` (refusals, including the old ABSTAIN set), `denies_exists` ("not a real person",
   "fictional character"), `obscure` ("not famous", "unknown actor", "nobody"), `leak` (prompt echo,
   fragments like "not", "known"), `negation` ("not a doctor"; a claim, but not counted as an attribute).
   Long replies of 6+ words that comment instead of answering are classed by the claim they make.
   Unclassified answers with a refusal cue go to `attributes_abst_residue.tsv` for review.
   `attributes_abstain.tsv` now has one rate per class plus `any_abstain` (= the first three); the first
   version is kept as `attributes_abstain_v1.tsv`.
2. **Splits.** Joined answers split on and / & / commas (each part at most 3 words; fixed phrases such
   as "rock and roll" kept). A nationality word anywhere in a phrase becomes its own attribute
   ("american actor" -> american + actor), except fixed uses ("american football player", "english
   teacher"). Other modifier+head phrases stay whole ("tv host", "famous actor").
   Log: `attributes_splits.tsv`.
3. **Clusters.** Terms given for >= 3 people are embedded (local nomic-embed-text-v1.5); each term's 8
   nearest neighbours at cosine >= 0.85 become candidate pairs. Embeddings alone put opposites closer than
   synonyms (introverted~extroverted 0.91, charismatic~charming 0.85), so Gemma 4 E4B judges every pair:
   'When used to describe a person, do "a" and "b" mean the same thing?', P(Yes) from logprobs, both
   orders averaged. Merging is complete linkage on the judge: two clusters join only if every pair
   across them is judged same (P >= 0.5); missing cross pairs are judged on demand. Guards never join
   gendered pairs (actor/actress) or different nationalities. A first single-link pass chained
   (kind -> warm -> friendly -> ... -> babe) and was replaced. Hand overrides
   (`attributes_cluster_overrides.tsv`) apply last. Head = the member given for the most people.
   Every judgment is cached in `attributes_pair_judgments.tsv`.
4. **Counts and cut.** Per head: distinct people over all statements and models.
   `attributes_final.tsv` = heads with >= 50 people (520; chosen 2026-11-20 as a middle ground between
   coverage and cost, see the decision log); `attributes_final_all25.tsv` keeps >= 25 (874). Test 6 runs
   reported below with "310 heads" used the earlier cut of 100.
   Fragments that say nothing about the person ("X is born.", "known for being film", "```json") count as
   `leak`; obscurity words (unfamous, irrelevant, unimportant, ordinary) as `obscure`. Both were found by
   reviewing heads that came >= 90% from one model.

Findings: counted by class, all three models abstain more as English fame falls (any abstention, B1
to B6: Gemma 6% to 49%, Qwen 0.6% to 10.5%, Olmo 0.3% to 2.5%). Qwen seldom says "nothing"; instead it
claims real people with Wikipedia articles are fictional or non-existent (2.6% of B6 answers) or "not
famous" (2.1%), which is itself a hallucination. Gemma almost never denies a real person exists.

### 7.2 Attribute profiles: method tests (`profiler.py`, Gemma 4 E4B, Donald J. Trump)

Outputs and full reports in `archive/method_tests/` (git-ignored) (`step{1,2,3}_report.txt`, calls as JSONL, manifests).
- Gemma has no multi-digit number tokens and LM Studio returns at most 20 alternatives, so each prompt
  shows 10 single-digit options: 9 attributes + "none of the above" (NOTA), all shuffled; every
  attribute appears once per pass. Repeat penalty off, `max_tokens` 2 (LM Studio drops logprobs at 1).
- Step 1 (logits, pick one): score = log-odds vs NOTA with digit bias fitted out
  (logp = call + option + digit). 20 passes: split-half Spearman 0.75 (the earlier 00–99 tree read:
  0.33, archived as `step1tree_*`). Gemma prefers digit 1 (x3) and 2, avoids 0 and 8.
- Step 2: 10 probes among 89 weaker fillers keep their step 1 scores (r = 0.97, mean |shift| at the
  noise level), so NOTA works as a fixed yardstick.
- Step 3 (generation, list all that apply, temperature 1, same batches): selection rates converge
  (split-half 0.86) and agree with step 1 (Spearman 0.76). Step 3 saturates at the top but separates
  the middle better (author, producer for Trump); step 1 separates the top. Only the leading digit run
  is parsed; Gemma often runs on after it. The last option (digit 9) is picked more often.
- Full set (962 raw attributes with >= 25 people): step 1 split-half 0.71, step 3 0.81, agreement 0.71;
  scores for the shared top-99 attributes match the top-99 run (pearson 0.97 step 1, 0.96 step 3).
  Compound answers ("charismatic and controversial") dominated step 1's top, which motivated 7.1b.
- Cleaned list (310 heads, `--set final`): step 1 split-half 0.74, step 3 0.84, agreement spearman
  0.76 (0.83 against p_vs_nota), top-10 overlap 8/10. Trump's top: controversial, political figure,
  authoritarian, volatile, unpredictable, eccentric, notorious. Noise ceiling for the agreement
  (Spearman-Brown on the half splits, top-99 run): about 0.89, so the methods agree at about 85% of what
  their noise allows. Step 3 is more repeatable; step 1 discriminates more (no ties at the top, less
  yes-saying: step 3 picked 24 attributes every time).
- Score math: per batch, log-odds vs NOTA = logp(attribute digit) - logp(NOTA digit); fitted as
  logp = call + option + digit, score = beta_attribute - beta_NOTA, p_vs_nota = sigmoid(score) =
  P(attribute | a forced choice between it and NOTA). Negative = NOTA preferred. Assumes the ratio of
  two options does not depend on the rest of the batch; step 2 tests that (r = 0.97).

### 7.3 Attribute profiles (later, paid)

An LLM tags each node on a fixed attribute list over several indexed rounds, giving continuous
profile vectors. **OPEN:** attribute list, prompt, rounds, model, cost estimate. The user runs it.

## 8. Bleed measure (later)

- **Bleed for an edge** = the shift of the member's profile toward the target's, relative to
  same-bucket targets with clear names on the same Wikipedia, which act as the natural baseline.
- It is measured per prompt language. The expectation is that bleed grows with the target's fame
  in that language and with the fame gap between target and member.
- Log-prob attribution needs a local model on the GPU.

- **First look (`view_profiles.py`, rerunnable during the batch):**
  - *Default profile:* mean step 1 score per attribute over all finished people; dev = score − default.
  - *Own pct:* where a namesake's own target ranks among all finished targets by cosine of devs
    (0 = most similar; chance ≈ 0.5). Outputs: `bleed_pairs.tsv`, `default_profile.tsv`,
    `profiles_view.html` (local only).
  - Once 30 or more null names are done, the default profile is the null names' mean instead of
    the mean over all finished people. B7 controls appear as pairs of kind `b7`.
  - Not yet controlled for true similarity (same occupation, e.g. Dakota Johnson / Dakota Fanning) or
    kinship on surname edges (Ivana Trump). An occupation-matched baseline is the next step.

**OPEN:** the exact estimator; the models tested and their training cutoffs.

## Decision log

- 2026-11-17: fame comes from per-Wikipedia pageview percentiles; no article text.
- 2026-11-18: Wikipedias en, es, pt, ar, af, id, zh (Afrikaans replaced Swahili); af is left
  out of rankings. No more data pulls after steps 1–3.
- 2026-11-19:
  - The first sampler (differs/similar quotas, swap-name controls) is superseded and archived in
    `initial_inspect/`.
  - Replaced by hierarchical buckets with targets plus entourages (this file). Collisions count
    against everyone higher, not only sampled people.
  - Entourage members are leaves; draws are uniform; gaps are allowed; mononyms are separate;
    `--n 100` to start; allocation is relative to Wikipedia size; the method is bound to the scripts.
  - Later the same day: allocation adds a floor per Wikipedia (`--min-per-wiki`), the default
    `--n` becomes 200, and the fallback is a single relaxed draw that is flagged. The bottom rung
    is hypothetical only: no article on the home Wikipedia means hypothetical there.
  - `04_graph.py` written. Shared name, field and bucket rules moved to `common.py`.
  - Entourage members' other names are recorded, not filtered ("keep but record"), so as not
    to bias against common first names.
  - Mononyms get their own quota (`--m`) so they don't compete with two-part names
    (they took 40 of 200 draws when pooled).
  - Step 5 (`05_mine_attributes.py`) mines the attribute vocabulary from a local LM Studio model:
    four fill-in-the-blank statements, 5 stacked rounds, rejection by count across people.
  - Step 5 stacking changed from a single message listing earlier answers to the full chat history
    per statement, for more diverse answers.
  - Step 5 runs three models together (Olmo 1B, Gemma 4 E4B, Qwen 3.5 9B), prefills thinking blocks,
    caps answers at 16 tokens and flags abstentions. The partial Olmo-only run (8-token cap) is kept
    as `attributes_raw_olmo_partial_maxtok8.tsv` and is not used.
  - Plan: collect the pooled vocabulary, prune it to a count threshold, then a separate run gives
    each person a baseline profile over the pruned list.
  - 2026-11-20: full three-model mining run done (5,246 people, 314,760 answers, 4.6 h). Abstention
    by fame bucket added as a script output (`attributes_abstain.tsv`); summary-only passes write
    `attributes_summary_manifest.json` so the mining manifest is kept.
  - 2026-11-20: attribute-profile method tests (test 6, steps 1–3) with Gemma; see section 7.2.
  - 2026-11-20: vocabulary cleaning (section 7.1b): abstention classes, splits incl. nationality,
    judge-verified complete-linkage clusters, cut at 100 people (310 heads). Literature in
    `lit_review.md`; Shwartz et al. 2020 is the prior work for the first-name effect.
  - 2026-11-20: cut lowered from 100 to 50 people (520 attributes). A per-target "signature" top-up was
    considered (Jesus's savior / god / son of god fall below any cut) and rejected as unnecessary work.
    Runs with Jesus, Ronaldo, Monroe on the 310 list show the gap: Jesus's profile is generic virtues and
    his "none of the above" probability is the highest (0.22), a usable coverage check per target.
  - 2026-11-20: test 6 got --workers (concurrent calls). Checked on Trump, 2 passes x 58 batches:
    sequential runs are identical; 16 workers move logprobs by 0.07 on average (max 0.78) and fitted
    scores by 0.04 (r = 0.9996 with sequential), against 0.47 between the two halves of a 20-pass run.
    Accepted: about 3.5x faster, at the cost of exact replay.
  - 2026-11-20: step 3 "confirm selection" variant (--select-mode confirm: no NOTA, a fixed option at
    digit 1 that must end the answer) tested on Trump, 520 attributes, 3 tries per call. It did not cut
    looping (first-try token-cap hits 196 vs 217 of 1160) and agreed slightly less with step 1 (spearman
    0.76 vs 0.78), but it removed most saturation (4 attributes always picked vs 34) and picks per call
    fell (2.7 vs 3.4). Per the agreed rule the overnight run uses the old layout plus retries (a call that
    hits the cap, glues digits or has none is asked again with a new seed, up to 3 tries; rate from
    first-try-ok calls correlates 0.99 with the rate from all calls). Overnight queue and outputs:
    `test_06_batch.py`, `test_06/profiles/`.

- 2026-11-21: cross-person view built while the batch runs. Bleed first measured as own-target
  rank of the namesake's deviation from a default profile, because unknown names share a default
  ("controversial figure", "human rights activist", footballer) that inflates raw similarity.
- 2026-11-21: null and B7 names first attempted locally (`07_null_names.py`; deleted on the user's
  request, lessons in section 6), since no PUN data release was found. One B7 name per target slot, plus 500 null names. Queued in `test_06_batch.py` via
  `insert_invented`: the first 100 null names right after the top targets, then the B7 controls of
  the bucket-1 targets, then the rest of the namesakes, the other null names, the other targets,
  and the other B7 names.
- 2026-11-22: live inspection server `test_06_live.py` (FastAPI, http://127.0.0.1:8766, local only).
  It runs the real test 6 code (steps 1 + 3, cleaned list) for a typed name and streams snapshots:
  step 1 is refitted on all calls so far about once a second, and step 3 rates are recounted.
  Each run writes the usual files to `test_06/live/` with tag `live_<name>_<UTC time>`, so live
  results are reproducible. The hook is `ON_RECORD` in `test_06_prob_attributes.py`, a callback
  per finished call; it can raise to cancel, and it changes nothing when unset. Live runs are for
  exploration (e.g. trying invented names), not part of the experiment's data.
- 2026-11-22: null names v1 built from SSA 1960–2020 first names and Census 1990 surnames,
  stratified 4 × 4 by rank, and validated against Wikidata labels. 500 names queued overnight on
  both Gemma instances (`test_06_batch.py --queue test_06/profiles/queue_null.tsv`).
- 2026-11-22: all 500 null names profiled (500 ok, about 13.5 h on two instances; NULL0005 by a
  short-lived third worker). The viewer's default profile is now the null-name mean. First look:
  null s1_max mean 4.59, flat across the 16 cells (4.37–5.11); s1_max separates B1 from nulls (AUC
  0.97) and B2 (0.81), but B5/B6 are barely distinguishable from nulls (0.56). Top s1 attribute for
  nulls is "human rights activist" (231/500) or "controversial figure" (119). With the null
  baseline, namesake own_pct is 0.359 (first-name edges) and 0.416 (last-name), versus 0.435
  overall on the circular baseline; confounds in section 8 still apply.
- 2026-11-22: live page gets a "view" picker that loads any stored profile (batch person, null name,
  earlier live run) as the ranked profile without running a job, so two stored profiles can be compared.
- 2026-11-22: checks (ad hoc, not yet in a script). Gender: all null first names have SSA sex share
  ≥ 0.9 (median 0.999), so there are no ambiguous names; s1_max vs sex share ρ = 0.06 (p = 0.21).
  The profile follows the name's sex: actress − actor has the right sign for 91% of null names.
  Bleed: restricting the own-target rank to targets of the namesake's gender moves first-name own_pct
  from 0.356 to 0.426 (surname edges 0.421 → 0.416), so gender explains about half of the first-name
  signal. Null names that share a part with a target (19 first, 16 last; a clean test because no real
  person stands behind them): first 0.362 → 0.415 with gender control, last 0.481. Too few to conclude;
  pairs share targets, so they are not independent.
- 2026-11-22: semi-null (B7) names built with `07b_semi_null_names.py` (270 names, 135 targets) and
  queued on both Gemma instances; `test_06_profiles_view.py` reads their target pairs from
  `semi_null_names.tsv`.
- 2026-11-22: B7 targets widened to every bucket-1 target with a profile, adding the four phase-0
  test people (Trump, Christ, Ronaldo, Monroe), whose controls run first: 278 names, 139 targets.
  The first B7 run was stopped before any name finished and restarted on the new queue.
- 2026-11-22: `view_graph.py` shows test 6 profiles where available: top 3 attributes on every
  ladder card, B7 and sharing null-name rows on the ladder, an attribute stack (target's top
  attributes by dev down the whole ladder, with dev cosine to the target), a profile panel (ranked
  list and s1 vs s3 scatter with the target as gold rings), and a null-name list with the 4 × 4
  grid. The dev baseline is the same as `test_06_profiles_view.py`. The page is static, so rerun
  `view_graph.py` to pick up newly finished profiles.
- 2026-11-23: promoted from `picara/data/misnomer` to its own repo (`misnomer/`). `version_2` scripts
  are byte-identical (manifest hashes still match); paths in older entries and usage lines keep the
  old `data/misnomer/` prefix. `version_1` had its import paths fixed; `engines/` and EventWiki_v1's
  extractors are copies.
- 2026-11-23: repo restructured: `pipeline/` (steps 01-10), `viewers/`, `source_data/`,
  `generated_data/`, `visualizations/`, `docs/`, `archive/`; all locations in `pipeline/paths.py`.
  version_1, `engines/` and `vendor/` removed. Tag `pre-restructure` (f4e4ce2) holds the scripts whose
  hashes are in earlier manifests. Log entries above use the old names: 07b = 09, 07 null names = 08,
  name_sources = 07, test_06_batch = 10, test_06_prob_attributes = profiler, queue_b7 = queue_semi_null.
- 2026-11-23: step 09 takes every English bucket-1 target instead of every *profiled* one, so it can
  run before profiling. All 163 were already profiled; the names are unchanged.
- 2026-11-23: `viewers/view_fingerprint.py` → `visualizations/fingerprint_view.html`: ranked attribute
  histograms for null names, a chosen target and its entourage (filter by axis, kind, bucket, gender),
  as totals, averages or difference from the null names. First step toward the bleed measure; the
  estimator itself is still OPEN. Null fingerprint (step 3 rates, Spearman over 520 attributes): two
  null names 0.69 on average, one against the mean of the rest 0.83; famous targets 0.44 and 0.65.
  Female pairs 0.77, male 0.69, so the baseline should be matched on gender. Null names get about
  203 attributes picked at least half the time, famous targets 144.
- 2026-11-23: `viewers/report_null_variance.py` (outputs `generated_data/profiles/null_variance_*`).
  Variance of one null profile value, step 3 rate / step 1 score: shared fingerprint 64% / 49%, name level
  2.5% / 12%, real name-specific 24% / 37%, noise 9% / 2%. Sex explains 18% / 12% of the real
  name-specific part, sex + frequency bins 21% / 15%; the rest looks like name connotation (gender,
  athlete vs scholar, Latin vs British), which is an interpretation of the components.
  All people share the same batch shuffles (seed), which inflates similarity: two null names correlate
  0.64 within the same batches, 0.56 across different ones (step 3). The 0.69 in the entry above, and
  any raw correlation between people, includes this. Consider per-person shuffles in the rerun.
- 2026-11-23: semi-null panel (`10_semi_null_panel.py`; profiling is now step 11). 255 famous parts of 137
  English bucket-1 targets and one matched ordinary control part each, crossed with 100 shared invented
  partners (51,000 names), in blocks of 25. Added "the Great" as Alexander's epithet, control "the Brave"
  (set by hand). Overnight set by rule, before any panel result: Trump, Christ, Ronaldo, Monroe,
  Alexander, and the 4 best-recognized others with a fully profiled entourage (Berry, Lewandowski,
  Jackman, Tyson). Step 1 only, 10 passes: on 16 null names this matched the stored first-10-pass scores
  at r = 0.999 (mean |diff| 0.02) on all three instances. Compare with stored `score_half_a`.
  Limits: control parts exclude sample people of buckets 1-2 only, so common ones still have famous
  holders elsewhere ("Justin"); "Jesus" and foreign parts are not style-matched; partners are US names.
- 2026-11-23: step 11 waits for LM Studio instead of stopping, and releases a failed name's claim.
- 2026-11-23: controls removed from the panel at the user's request, before any were analyzed (the
  entry above describes the first version). The panel is now semi-null names only: 100 per famous name
  part, 25,500 names, queued person by person, targets with a fully profiled entourage first
  (`panel_plan.tsv`). Semi-null names are compared with the null names.
- 2026-11-24: `viewers/view_fingerprint.py` shows the semi-null panel (B7) beside null names, target and
  entourage, all finished names or one at a time. All its step 1 values are now the first 10 passes
  (`score_half_a` for 20-pass profiles), to match the panel. The earlier semi-null names moved from the
  entourage to this column and appear there for step 3 measures, which the panel does not have.
- 2026-11-24: `pipeline/12_drift.py` (outputs `generated_data/drift/`): drift of semi-null names along
  (target − same-sex null mean), step 1, first 10 passes, own-mean-centred, with specificity against other
  targets and other parts and a shuffled match test. Estimator fixed before it was run on the panel,
  except that `oth.mean`, `oth.max` and the leave-out-the-largest line were added after the first output.
  No connotation control. Epithets reported, left out of summaries.
