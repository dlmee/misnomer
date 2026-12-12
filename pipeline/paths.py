"""Every data location, in one place. Scripts import from here instead of building paths themselves."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = ROOT / "pipeline"
DOCS_DIR = ROOT / "docs"
VIZ_DIR = ROOT / "visualizations"               # built HTML pages

SOURCE_DIR = ROOT / "source_data"               # what we pulled or were given
WIKIDATA_DIR = SOURCE_DIR / "wikidata"          # 01: one parquet per query
WIKIDATA_TEST_DIR = SOURCE_DIR / "wikidata_test"  # 01 --limit smoke tests
PAGEVIEWS_DIR = SOURCE_DIR / "pageviews"        # 02: one parquet per month
RAW_DIR = SOURCE_DIR / "pageviews_raw"          # 02 scratch: dump files (deleted after filtering)
CENSUS_DIR = SOURCE_DIR / "census"              # 07: SSA first names, Census surnames

GENERATED_DIR = ROOT / "generated_data"         # what our scripts made
STAGE_DIR = GENERATED_DIR / "01_stage"          # 00_stage_people.py: English fame, buckets, names, B1 descriptions
SAMPLE_DIR = GENERATED_DIR / "02_sample_names"  # 02_sample_names.py: targets, entourage, semi-null, null, competition
DISCOVER_DIR = GENERATED_DIR / "03_discover_open_questions"  # 03_discover_open_questions.py: the frozen question set
ANSWER_DIR = GENERATED_DIR / "04_answer_questions"   # 04_answer_questions.py: every test answer
ANALYSIS_DIR = GENERATED_DIR / "05_analysis_and_visualization"  # 05_analysis_and_visualization.py: drift, tests, browser
PEOPLE_DIR = GENERATED_DIR / "03_people"        # 03
GRAPH_DIR = GENERATED_DIR / "04_graph"          # 04: nodes, edges, slots, targets (+ mononym_*)
ATTRIBUTES_DIR = GENERATED_DIR / "05-06_attributes"   # 05, 06
NAMES_DIR = GENERATED_DIR / "08-10_names"       # 08, 09, 10: null and semi-null names
PROFILES_DIR = GENERATED_DIR / "11_profiles"    # 11: queues, logs, result tables
CALLS_DIR = PROFILES_DIR / "calls"              # 11: per-person files
PANEL_DIR = GENERATED_DIR / "11_profiles_panel"   # 11 --step1-only: the semi-null panel
DRIFT_DIR = GENERATED_DIR / "12_drift"            # 12: drift of semi-null names toward their target
ADHOC_DIR = GENERATED_DIR / "adhoc"             # profiler.py run by hand
LIVE_DIR = GENERATED_DIR / "live_server"        # viewers/live_server.py runs (private, git-ignored)
ATLAS_DIR = GENERATED_DIR / "export_atlas"           # viewers/export_atlas.py
OPEN_FIELDS_SMOKE_DIR = GENERATED_DIR / "open_fields_smoke"  # open-field smoke runs, read by viewers/view_open_fields.py

# phase 2 (branch phase_2): small, committed outputs in their own tree
PHASE2_DIR = ROOT / "generated_data_phase_2"
SELECT_DIR = PHASE2_DIR / "01_select_targets"   # 01_select_targets.py / 01_import_stimuli.py: targets and names
STIMULI_DIR = SOURCE_DIR / "Misnomer full name generation"   # Gus's constructed stimuli (dev / test), read by 01_import_stimuli.py
QUESTIONS_P2 = SOURCE_DIR / "questions" / "phase2_questions.tsv"   # the 6 question types x 2 wordings (hand-written)
REFERENCE_DIR = PHASE2_DIR / "02_reference_facts"   # 02_reference_facts.py: Wikidata values for the targets
ANSWER_P2_DIR = PHASE2_DIR / "03_answer_questions"   # 03_answer_questions.py: answers.jsonl per model and run
SCORE_DIR = PHASE2_DIR / "04_score_answers"          # 04_score_answers.py: abstention, drift, ranks, labeling sheet
