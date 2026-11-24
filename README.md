# misnomer

Does a famous person's attribute profile bleed onto same-named people in an LLM?

Start with `docs/true_methodology.md` (spec and decision log).

## Layout
| folder | what |
|---|---|
| `pipeline/` | the steps, run in numeric order; `paths.py` holds every location |
| `viewers/` | scripts that build the HTML pages, plus the live server |
| `source_data/` | what we pulled or were given (Wikidata, pageviews, Census/SSA names) |
| `generated_data/` | what the pipeline made |
| `visualizations/` | built HTML pages |
| `docs/` | methodology, literature review |
| `archive/` | early designs and method tests; kept for the record, not runnable in place |

## Setup
`uv venv --python 3.10 .venv && uv pip install -r requirements.txt`. Steps 5, 6 and 10 need LM Studio
(URL and models are set in the scripts).

## Pipeline
Run as `.venv/bin/python pipeline/<step>`.

| step | makes |
|---|---|
| `01_wikidata_people.py` | `source_data/wikidata/` |
| `02_pageviews.py` | `source_data/pageviews/` |
| `03_build_tables.py` | `generated_data/people/` |
| `04_graph.py` | `generated_data/graph/`: targets and their namesakes |
| `05_mine_attributes.py` | `generated_data/attributes/`: raw descriptors |
| `06_clean_attributes.py` | `generated_data/attributes/`: the final list |
| `07_name_sources.py` | `source_data/census/` tables |
| `08_null_names.py` | `generated_data/names/`, `profiles/queue_null.tsv` |
| `09_semi_null_names.py` | `generated_data/names/`, `profiles/queue_semi_null.tsv` |
| `10_profile_people.py` | `generated_data/profiles/` (one run per queue: `--queue`) |

Shared modules: `common.py`, `paths.py`, `profiler.py` (the profiling method used by step 10).
