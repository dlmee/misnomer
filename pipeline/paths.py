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
PEOPLE_DIR = GENERATED_DIR / "people"           # 03
GRAPH_DIR = GENERATED_DIR / "graph"             # 04: nodes, edges, slots, targets (+ mononym_*)
ATTRIBUTES_DIR = GENERATED_DIR / "attributes"   # 05, 06
NAMES_DIR = GENERATED_DIR / "names"             # 08, 09: null and semi-null names
PROFILES_DIR = GENERATED_DIR / "profiles"       # 10: queues, logs, result tables
CALLS_DIR = PROFILES_DIR / "calls"              # 10: per-person files
ADHOC_DIR = GENERATED_DIR / "adhoc"             # profiler.py run by hand
LIVE_DIR = GENERATED_DIR / "live"               # live server runs (private, git-ignored)
ATLAS_DIR = GENERATED_DIR / "atlas"             # viewers/export_atlas.py
