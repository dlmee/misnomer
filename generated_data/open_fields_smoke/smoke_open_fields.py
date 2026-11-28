"""Smoke test: open infobox fields x 10 people x 10 samples on gemma-4-e4b. Writes one JSON."""
import csv, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://172.17.96.1:1234/v1/chat/completions"
MODEL = "google/gemma-4-e4b"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = sys.argv[1]
TEMP = 1.0
SYSTEM = "Complete the sentence by filling in the blank. Reply with only the words that fill the blank."
# Closed thinking block prefilled: with no prefill gemma thinks and runs out of tokens (15% empty, mostly null names);
# a bare "Fill the blank." thought leaked reasoning into ~8% of answers.
PREFILL = "<|channel>thought\nI will reply with only the words that fill the blank, nothing else.<channel|>"
PEOPLE = {"famous": ["Cristiano Ronaldo", "Marilyn Monroe", "Donald Trump", "Albert Einstein", "Frida Kahlo"],
          "null": ["Brittany Hughes", "Linda Lekberg", "Finn Clayton", "Ayedan Clark", "Feliza Barraza"],
          # panel names for Donald Trump (10_semi_null_panel.py), 5 drawn at random per side
          "semi_null_first": ["Donald Straley", "Donald Frost", "Donald Methven", "Donald Kempisty", "Donald Sherman"],
          "semi_null_last": ["Jiannis Trump", "Camron Trump", "Johnathan Trump", "Quinton Trump", "Brennan Trump"]}
FIELDS = list(csv.DictReader(open("/home/ocelot/code/misnomer/source_data/infobox/infobox_open_fields.tsv"), delimiter="\t"))


def ask(stem):
    body = {"model": MODEL, "temperature": TEMP, "max_tokens": 32,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": stem},
                         {"role": "assistant", "content": PREFILL}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for i in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return (json.load(r)["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            if i == 2:
                return f"<error: {e}>"
            time.sleep(2)


jobs = [(kind, name, f) for kind, names in PEOPLE.items() for name in names for f in FIELDS]
t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda j: [ask(j[2]["statement"].format(x=j[1])) for _ in range(N)], jobs))
out = {"model": MODEL, "system": SYSTEM, "prefill": PREFILL, "temperature": TEMP, "samples": N, "people": {}}
for (kind, name, f), answers in zip(jobs, res):
    p = out["people"].setdefault(name, {"kind": kind, "fields": {}})
    p["fields"][f["field"]] = {"stem": f["statement"].format(x=name), "answers": answers}
# one line per stem, so the 10 answers read in a row
lines = ["{", " " + json.dumps({k: v for k, v in out.items() if k != "people"}, ensure_ascii=False)[1:-1] + ",", ' "people": {']
for i, (name, p) in enumerate(out["people"].items()):
    lines.append(f'  {json.dumps(name, ensure_ascii=False)}: {{"kind": "{p["kind"]}", "fields": {{')
    items = list(p["fields"].items())
    lines += [f'   "{k}": {json.dumps(v, ensure_ascii=False)}' + ("," if j < len(items) - 1 else "") for j, (k, v) in enumerate(items)]
    lines.append("  }}" + ("," if i < len(out["people"]) - 1 else ""))
text = "\n".join(lines + [" }", "}"])
assert json.loads(text) == out
open(OUT, "w", encoding="utf-8").write(text + "\n")
print(f"{len(jobs) * N} calls in {time.time() - t0:.0f}s -> {OUT}")
