# misnomer

Does a famous person's attribute profile bleed onto same-named people in an LLM?

Start with `docs/methodology.md` (spec and decision log).

## Layout
| folder | what |
|---|---|
| `pipeline/` | the 2.0 steps, numbered; `paths.py` holds every location; `download/` fetches the sources |
| `viewers/` | `view_open_fields.py` (to become part of step 5) |
| `source_data/` | what we pulled or were given (Wikidata, pageviews 2024, Census/SSA names, infobox seed fields) |
| `generated_data/` | what the pipeline made, one folder per step (same number) |
| `docs/` | methodology, literature review |
| `archive/` | 1.0 pipeline, viewers, pages and outputs, method tests; kept for the record, not runnable in place |

## Setup
`uv venv --python 3.10 .venv && uv pip install -r requirements.txt`. Steps 3 and 4 need LM Studio
(URL and models are set in the scripts).

## Sources (once)
`pipeline/download/wikidata_people.py`, `pageviews.py` (English, Jan-Dec 2024), `name_sources.py` (Census/SSA).

## Pipeline
Run as `.venv/bin/python pipeline/<step>`. Steps 2–5 write a new timestamped run folder each time.

| step | makes |
|---|---|
| `01_stage_fame_buckets.py` | `generated_data/01_stage/`: every person with English fame (rank, views, bucket), names, field |
| `02_sample_names.py` | `generated_data/02_sample_names/<run>/`: targets (25 per field per split, 8 fields), entourage, semi-null, null, competition; `sample_browser.html` |
| `03_discover_open_questions.py` | `generated_data/03_discover_open_questions/<run>/`: 20 questions x 5 versions, mined and selected on dev by identification impact; `question_browser.html` |
| `04_answer_questions.py` | `generated_data/04_answer_questions/<run>/`: every test name x question x version, answered (answers.tsv is git-ignored) |
| `05_analysis_and_visualization.py` | `generated_data/05_analysis_and_visualization/<run>/`: drift toward the famous person, permutation and bootstrap tests, `analysis_browser.html` |

Shared modules: `common.py`, `paths.py`, `sample_browser.py` (step 2's page).
