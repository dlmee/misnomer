# Annotating the dev sample (setup for a second annotator)

The current sample is `generated_data_phase_2/05_annotations/20261212-152031_300_length/`: 300 replies,
3 models (qwen3.5-9b, olmo-3-7b-instruct, qwen3.5-4b) x 2 prompt variants (no length instruction /
"Be concise, no more than 5 sentences.") x 50, from Gus's to-annotate names. Replies come in batches of six,
one per model x variant in shuffled order, so you can stop after any batch. The page and the Sheet show the
question without the length instruction; `sample_key.tsv` has the variant (`length_variant`), so don't open it
while labelling.

The repo carries everything the page needs (the sample with its comparison replies, the step-1 targets,
the step-2 Wikidata facts and articles); no model, GPU or LM Studio is needed.

## Two ways to label

**A. In the Sheet** (no setup): the tab `gus_v3` of the annotation spreadsheet has all 300 rows, with
checkboxes and dropdowns. Labels are read back with `pipeline/sheet_sync.py pull --who gus --tab gus_v3`.

**B. On the labelling page** (keyboard shortcuts, highlighting, done counter):

```bash
git clone https://github.com/dlmee/misnomer.git && cd misnomer && git checkout phase_2   # or: git pull
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
.venv/bin/python pipeline/annotation_server.py --sheet-tabs gus=gus_v3
```

Open http://127.0.0.1:8765 and enter your name (`gus`). Labels save on every change to
`05_annotations/20261212-152031_300_length/labels_gus.jsonl` (and `labels_gus.csv`); these files are
git-ignored, so they stay on your machine until synced or sent.

**Sync button** (optional): copies your labels to the `gus_v3` tab and brings back edits made in the Sheet.
It needs two values Dillon sends you privately (never commit them):

```bash
export MISNOMER_SHEET_URL='<web app url>' MISNOMER_SHEET_SECRET='<secret>'
```

Without them the page works the same, without the button. Use one place per reply: either the page (then
Sync) or the Sheet, not both at once for the same rows.

Not available off Dillon's machine: the "compare with the article" panel's embedding method (it needs the
article embeddings and LM Studio). The Levenshtein comparison against the facts and article works.

## Label scheme

Hover any label or choice on the page for its definition; the Guide panel lists them all. The definitions live in
one list (`GLOSSARY` in `pipeline/annotation_server.py`), which will also become the Sheet's glossary tab. In
short: whether the reply declines / suggests why the name is unknown / asks for clarification / redirects (and to
whom); whom the claims are about (the name as given, the comparison person, someone else, no claims); for
invented names, how the claims relate to the comparison person (domain, identity-specific, competitor
identity-specific, relation, unrelated; related_to names the competitor or relative), entity grounding, and
whether the name is plausible (plausible unless changed); for real people, correctness (supported, partly
supported, partly contradicted, contradicted, unverifiable) and a verified hallucination box (key `m`: a
claim checked and found false). Flag anything worth discussing with the discuss
button (key `g`) and say why in notes.
