"""Shared edition list and Wikidata TSV parsing for the harvester; paths are in paths.py."""

from __future__ import annotations

import re


# Language Wikipedias we measure fame in. Order is the column order in the outputs.
WIKIS = ["en", "es", "pt", "ar", "af", "id", "zh"]
# Label languages: the editions plus Wikidata's "mul" (default for names written the same everywhere).
LABEL_LANGS = WIKIS + ["mul"]

# Generic client name; Wikimedia asks for a descriptive User-Agent.
USER_AGENT = "picara-namesake-harvester/0.1 (research script; python-requests)"

ENTITY_PREFIX = "http://www.wikidata.org/entity/"
_ESC = re.compile(r"\\(.)")
_ESC_MAP = {"t": "\t", "n": "\n", "r": "\r", '"': '"', "\\": "\\"}


def parse_cell(cell: str):
    """One SPARQL TSV cell -> Python value. IRIs of entities become QIDs, literals lose quotes/lang tags."""
    if cell == "":
        return None
    if cell[0] == "<" and cell[-1] == ">":
        iri = cell[1:-1]
        return iri[len(ENTITY_PREFIX):] if iri.startswith(ENTITY_PREFIX) else iri
    if cell[0] == '"':
        body = cell[1:cell.rfind('"')]
        return _ESC.sub(lambda m: _ESC_MAP.get(m.group(1), m.group(1)), body)
    return cell


def title_key(title: str) -> str:
    """Wikidata sitelink titles use spaces; the pageview dumps use underscores."""
    return title.replace(" ", "_")


# ---------------------------------------------------------------- known names, fields, fame buckets
# Used by 04_graph.py. Rules documented in README.md, methodology section 3.

BIG = ["en", "es", "pt", "ar", "id", "zh"]   # Afrikaans is reported but never ranked on

TITLES = {"sir", "dame", "lord", "lady", "saint", "st.", "pope", "king", "queen", "prince", "princess",
          "emperor", "empress", "dr.", "general", "sultan", "sheikh", "imam", "ayatollah", "president",
          "mother", "father", "sister", "brother", "mahatma", "swami"}   # honorifics, not given names
PARTICLES = {"van", "von", "de", "da", "do", "dos", "das", "del", "della", "di", "du", "la", "le", "der",
             "den", "ten", "ter", "bin", "ibn", "bint", "al", "el", "y", "e", "af", "zu"}
# Roman numerals only in capitals, so "Jet Li" keeps "Li"
SUFFIX = re.compile(r"^((?i:jr\.?|sr\.?)|[IVXLC]+|\d+(?i:st|nd|rd|th))$")
REGNAL = re.compile(r"\s[IVXLC]+$")    # "John Paul II", "Haile Selassie I": a regnal name unless the family name matches
NOT_SURNAMES = {"Christ", "Killer"}   # epithets that parse as a surname ("Jesus Christ", "Zodiac Killer")
CHINESE_CIT = re.compile(r"China|Taiwan|Hong Kong|Macau|Singapore|Korea|dynasty|Qin|Wuyue|Song|Tang|Han", re.I)
COMPOUND_SURNAMES = {"欧阳", "歐陽", "司马", "司馬", "诸葛", "諸葛", "上官", "东方", "東方", "皇甫", "尉迟", "尉遲",
                     "公孙", "公孫", "慕容", "令狐", "长孙", "長孫", "宇文", "夏侯", "轩辕", "軒轅"}
FIRST_OK = r"[^\W\d_][\w'\-]*"   # a usable first name: starts with a letter, no spaces or digits

FIELDS = [  # the field matching the most occupations wins; list order breaks ties
    ("crime", r"criminal|murderer|inmate|terrorist|serial killer|trafficker|gangster|drug lord|fraudster|mobster"),
    ("sport", r"player|athlete|footballer|boxer|wrestler|racing driver|cyclist|swimmer|tennis|golfer|skier|"
              r"sprinter|runner|driver|motorcyclist|coach|jockey|fencer|rower|gymnast|sport|martial art|chess|skater|cricketer|"
              r"mixed martial|climber|surfer|weightlifter|judoka|archer|shooter|referee|olympic"),
    ("politics", r"politician|diplomat|monarch|military|soldier|officer|lawyer|judge|jurist|civil servant|"
                 r"activist|revolutionary|aristocrat|noble|ruler|statesperson|head of state|royal"),
    ("music", r"singer|musician|composer|rapper|songwriter|guitarist|pianist|drummer|disc jockey|conductor|"
              r"record producer|violinist|bassist|vocalist|music"),
    ("film_tv", r"actor|actress|film director|director|presenter|comedian|television|model|screenwriter|"
                r"film producer|youtuber|influencer|streamer|internet celebrity|dancer|pornographic"),
    ("religion", r"priest|cleric|saint|bishop|theologian|imam|rabbi|monk|nun|missionary|prophet|pastor|"
                 r"religious|preacher|pope|caliph"),
    ("science", r"scientist|physicist|chemist|mathematician|biologist|astronomer|engineer|physician|"
                r"professor|academic|economist|philosopher|historian|researcher|inventor|psychologist|"
                r"university teacher|computer scientist|geologist|botanist|zoologist|linguist"),
    ("business", r"businessperson|entrepreneur|executive|investor|banker|industrialist|financier|"
                 r"business magnate|merchant|chief executive"),
    ("arts_letters", r"writer|poet|novelist|journalist|painter|artist|photographer|architect|sculptor|"
                     r"author|illustrator|cartoonist|essayist|playwright|editor|designer"),
]
_FIELD_RE = [(f, re.compile(rx, re.I)) for f, rx in FIELDS]

# fame buckets on one Wikipedia, by percentile; 0 = no article there
BUCKETS = [(1, 99.9), (2, 99.0), (3, 95.0), (4, 80.0), (5, 50.0), (6, -1.0)]
BUCKET_NAMES = {1: "B1 >=99.9", 2: "B2 99-99.9", 3: "B3 95-99", 4: "B4 80-95", 5: "B5 50-80", 6: "B6 <50"}


def known_name(label):
    """Common name -> (first, last) as people say it; last None for one-word names."""
    if not isinstance(label, str) or re.search(r"[\d()]", label) or label.lower().startswith("the "):
        return None, None
    core = label.split(",")[0].strip()
    core = re.split(r"\s+(?:of|the|von der)\s+", core, maxsplit=1)[0] if re.search(r"\s(?:of|the)\s", core) else core
    toks = [t for t in core.split() if t]
    while toks and toks[0].lower() in TITLES:
        toks = toks[1:]
    while len(toks) > 1 and SUFFIX.match(toks[-1]):
        toks = toks[:-1]
    if not toks:
        return None, None
    if len(toks) == 1:
        return toks[0], None
    j = len(toks) - 1
    while j > 1 and toks[j - 1].lower() in PARTICLES:
        j -= 1
    return toks[0], " ".join(toks[j:])


def split_cjk(label, chinese_like):
    """zh label -> (given, family): split on the middle dot, or surname-first for Chinese/Korean people."""
    if not isinstance(label, str):
        return None, None
    label = re.sub(r"\s*[（(].*?[)）]", "", label).strip()
    for sep in ("·", "・", "•"):
        if sep in label:
            parts = [p for p in label.split(sep) if p.strip()]
            if not parts:
                return None, None
            return (parts[0], parts[-1]) if len(parts) > 1 else (parts[0], None)
    if chinese_like and re.fullmatch(r"[一-鿿]{2,4}", label):
        fam = label[:2] if label[:2] in COMPOUND_SURNAMES else label[:1]
        return label[len(fam):], fam
    return None, None


def add_names(p):
    """Adds first, last (known name from the English/mul label), family_first, first_<lang>, last_<lang>."""
    import numpy as np
    fl = p["label"].map(known_name)
    p["first"] = fl.str[0]
    p["last"] = fl.str[1]
    # "Xi Jinping": Wikidata's family name is the first word, so the order is family-first
    swap = p["last"].notna() & p["family_en"].notna() & (p["family_en"] == p["first"]) & (p["family_en"] != p["last"])
    p.loc[swap, ["first", "last"]] = p.loc[swap, ["last", "first"]].to_numpy()
    p["family_first"] = swap
    chinese_like = p["citizenship"].fillna("").str.contains(CHINESE_CIT)
    for lang in WIKIS:
        if lang == "zh":
            fl = [split_cjk(l, c) for l, c in zip(p["label_zh"], chinese_like)]
            p["first_zh"] = [a for a, _ in fl]
            p["last_zh"] = [b for _, b in fl]
            continue
        src = p[f"label_{lang}"]
        if lang in ("en", "es", "pt", "af", "id"):
            src = src.fillna(p["label_mul"]).fillna(p["label_en"])
        src = src.map(lambda l: re.sub(r"\s*\(.*?\)", "", l).strip() if isinstance(l, str) else l)
        fl = src.map(known_name)
        a, b = fl.str[0], fl.str[1]
        toks = src.where(p["family_first"]).str.split()
        p[f"first_{lang}"] = np.where(p["family_first"] & b.notna(), toks.str[1:].str.join(" "), a)
        p[f"last_{lang}"] = np.where(p["family_first"] & b.notna(), toks.str[0], b)
    return p


def field_of(occs):
    if not isinstance(occs, str) or not occs:
        return "other"
    parts = occs.split("; ")
    hits = {f: sum(bool(rx.search(o)) for o in parts) for f, rx in _FIELD_RE}
    best = max(hits.values())
    return next(f for f, _ in FIELDS if hits[f] == best) if best else "other"


# Extra cues for Wikidata short descriptions ("President of the United States", "American businessman"),
# added to FIELDS when the field is read from a description.
DESC_EXTRA = {
    "crime": r"assassin|killer|outlaw|kidnapper|rapist|sex offender",
    "politics": r"president|prime minister|chancellor|senator|governor|congress(wo)?man|dictator|emperor|empress|"
                r"\bking\b|\bqueen\b|pharaoh|tsar|sultan|first lady|supreme leader|secretary of|minister of|"
                r"foreign minister|princess|\bprince\b|duke|duchess|consort|heir|general\b|warlord|conqueror",
    "religion": r"apostle|guru|cult leader|religious leader|mystic|occultist|baptist|catholic|evangelist|"
                r"founder of (islam|buddhism|christianity|sikhism)|central figure of|spiritual|televangelist|\bnun\b",
    "film_tv": r"television host|talk show|podcaster|internet personality|socialite|reality television",
    "business": r"businessman|businesswoman|chief executive|\bceo\b|magnate|billionaire|founder of",
    "science": r"psychologist|neuroscientist|astronaut|surgeon",
}
_DESC_RE = [(f, re.compile(rx + ("|" + DESC_EXTRA[f] if f in DESC_EXTRA else ""), re.I)) for f, rx in FIELDS]


def field_of_description(desc):
    """Field from a short description: the field whose cue appears first (descriptions lead with the main
    role: "actor and musician" is film_tv); list order breaks ties; None if no cue matches."""
    if not isinstance(desc, str) or not desc:
        return None
    first = {f: m.start() for f, rx in _DESC_RE if (m := rx.search(desc))}
    return min(first, key=lambda f: (first[f], [g for g, _ in FIELDS].index(f))) if first else None


def bucket_of(pct, has):
    """Percentile on one Wikipedia -> bucket 1..6; 0 where the person has no article there."""
    import numpy as np
    out = np.zeros(len(pct), dtype=np.int8)
    v = np.asarray(pct, dtype=float)
    for b, lo in reversed(BUCKETS):
        out[v >= lo] = b
    out[~np.asarray(has, dtype=bool)] = 0
    return out
