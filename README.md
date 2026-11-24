# misnomer

Research Log: https://docs.google.com/document/d/1R4rsjCiY1RiTiiH0GPeWkBeUOGhQRvl2X3rrOidbKso/edit?usp=sharing 

Does a famous person's attribute profile bleed onto same-named people in an LLM?

Promoted from `picara/data/misnomer` on 2026-11-23.

- `version_2/` current work. `version_2/true_methodology.md` is the spec and decision log.
- `version_1/` superseded first attempt (SSA names + article propositions).
- `census_data/` SSA and Census name lists.
- `engines/`, `vendor/EventWiki_v1/` copies from picara, used by `version_1` only.
- `chat_history/` private, git-ignored.

Setup: `uv venv --python 3.10 .venv && uv pip install -r requirements.txt`

Run from the repo root, e.g. `.venv/bin/python version_2/view_graph.py`. Usage lines in
`version_2` scripts and docs still say `python data/misnomer/version_2/...`; drop the
`data/misnomer/` prefix. The scripts are unedited so they still match the `script_sha256` values
in run manifests. Old manifests also hold absolute `out_dir` paths under picara; nothing reads them.
