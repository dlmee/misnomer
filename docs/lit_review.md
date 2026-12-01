# Literature review: namesake bleed

Source: a web literature search run on 2026-11-20 by a subagent. Citations marked "not re-checked"
were confirmed from the agent's own knowledge only. Verify every entry before citing it in a paper.

## 1. Verdict

The idea has been partly anticipated, but the full design looks new. No work found tests whether a
famous person's attributes carry over into elicited attribute profiles of real and fictional
namesakes, split by first name versus surname, prompt language, or the fame gap in each language.

## 2. Closest prior work

### Shwartz, Rudinger & Tafjord (2020), "You are grounded!": Latent Name Artifacts in Pre-trained Language Models

EMNLP 2020. <https://aclanthology.org/2020.emnlp-main.556/>

- Given names are "grounded" in famous people. Prompted with a given name alone, GPT-2-XL completes
  the surname of a prominent person.
- "Donald is a…" completions differ from those for other names and are more negative.
- Politicians bias their given names the most.
- Swapping names changes reading-comprehension answers.

**This is the first-name version of the Trump effect, and the paper to position against.**

What it does not cover: it uses GPT-2-era models, English only, no fictional versus real namesakes,
no surnames, no fame dose-response, and no cross-lingual analysis. It frames the effect as a name
artifact or bias, not as hallucination.

### Ji & Rzepka (2024), "Fame Bias: LLMs Change Their Judgement Depending on Personal Name"

PRICAI 2024.
<https://eprints.lib.hokudai.ac.jp/repo/huscap/all/96195/PRICAI_2024%2015%E2%80%9320_.pdf>

- Replaces names in ROCStories and XNLI with celebrity or ordinary names; task accuracy shifts.
- Measures task accuracy, not attribute transfer, and has no per-language fame measure.
- Framed as bias.

### Chiang & Lee (2024), "Merging Facts, Crafting Fallacies"

Findings of ACL 2024. <https://aclanthology.org/2024.findings-acl.160>

- Introduces AmbigBio (500 ambiguous names) and the D-FActScore metric.
- Model-written biographies merge facts from different people who share a name.
- Framed as hallucination, but it is factual conflation between real namesakes, not trait bleed.
  It does not look at fame or language.

### Zhang et al. (2024), "Knowledge Overshadowing Causes Amalgamated Hallucination", and "The Law of Knowledge Overshadowing"

arXiv 2407.08039 (2024); the second is Findings of ACL 2025.

- Dominant, popular knowledge overrides less popular conditions.
- Hallucination rises log-linearly with relative popularity.
- The best mechanistic precedent for a fame-gap dose-response, though it is not about names.
- Framed as hallucination.

### Staufer, Hartmann & Baroud (2026), "No PUN Intended: Plausible Unknown Names for Person-Centred LLM Evaluation"

arXiv 2608.21206, under review.

- Describes "famous-name attractors" and wrong-person attribution as confounds.
- Releases 300 validated unknown names.
- Does not measure bleed, but is useful for building fictional-namesake controls.

### Lee et al. (2024), AmbigDocs

arXiv 2404.12447.

- QA over documents about different entities that share a name; models merge the answers.
- Retrieval setting.

## 3. Adjacent work

- **"To Know or Not To Know?"** (arXiv 2407.17125): given an ambiguous name, LLMs default to the more
  popular entity, with popularity measured by Wikipedia pageviews.
- **AmBench, "Can LLMs Really Recognize Your Name?"** (arXiv 2505.14549): ambiguous names are
  recognised much less reliably than popular ones.
- **Gautam, Subramonian, Lauscher & Keyes (2024), "Stop! In the Name of Flaws"** (GeBNLP 2024,
  arXiv 2405.17159): validity problems with using names as proxies for demographics. This matters
  for our controls.
- **"Who Does This Name Remind You of?"** (arXiv 2601.12771): uses an LLM's recall of famous people
  with the same name as a feature for predicting nationality.
- **"Presumed Cultural Identity: How Names Shape LLM Responses"** (arXiv 2502.11995).
- **A Wikidata-based cross-lingual knowledge framework** (KaLLM 2026,
  aclanthology.org/2026.kallm-1.19): controls for sitelink popularity and separates question
  language from entity language.
- **WildHallucinations** (arXiv 2407.17468): more hallucination on entities that have no Wikipedia
  page.
- **Real-world cases:** the Bing lawsuit over conflating a man with a same-named terrorist, and
  Walters v. OpenAI. No systematic study of same-name defamation was found.

## 4. Citations given earlier from memory (checked)

| Citation | Status |
|---|---|
| AmbER: Chen, Gudipati, Longpre, Ling & Singh (ACL 2021), "Evaluating Entity Disambiguation and the Role of Popularity in Retrieval-Based NLP" | Correct (arXiv 2106.06830). Retrievers do about 2× worse on the less popular entity with the same name. |
| AmbigQA: Min, Michael, Hajishirzi & Zettlemoyer (EMNLP 2020) | Correct (not re-checked). Ambiguity in open-domain questions. |
| PopQA: Mallen, Asai, Zhong, Das, Khashabi & Hajishirzi (ACL 2023) | Correct (not re-checked). Accuracy falls for less popular entities (by pageviews); retrieval helps on the long tail. |
| Kandpal, Deng, Roberts, Wallace & Raffel (ICML 2023), long-tail knowledge | Correct (not re-checked). QA accuracy tracks the number of relevant pretraining documents. |
| FActScore: Min et al. (EMNLP 2023) | Correct (not re-checked). Atomic-fact precision for biographies is worse for rarer people. |
| Kadavath et al. (2022), arXiv 2207.05221 | Correct (not re-checked); preprint only. Models are fairly well calibrated on P(True) and P(IK). |
| Qi, Fernández & Bisazza (EMNLP 2023), "Cross-Lingual Consistency of Factual Knowledge in Multilingual Language Models" | Correct (not re-checked). Consistency depends on language similarity, and scaling does not fix it. |
| X-FACTR: Jiang, Anastasopoulos, Araki, Ding & Neubig (EMNLP 2020) | Correct (not re-checked). Factual probing in 23 languages; recall is much lower outside English. |
| Hofmann, Kalluri, Jurafsky & King, Nature 633:147–154 (2024), "AI generates covertly racist decisions about people based on their dialect" | Correct. Matched-guise probing (arXiv 2403.00742). |
| Haim, Salinas & Nyarko (2024), "What's in a Name? Auditing LLMs for Race and Gender Bias" | Correct. arXiv 2402.14875, preprint. |
| Marked Personas: Cheng, Durmus & Jurafsky (ACL 2023) | Correct (not re-checked). |
| Calibrate Before Use: Zhao, Wallace, Feng, Klein & Singh (ICML 2021) | Correct (not re-checked). Content-free ("N/A") calibration. |
| Zheng, Zhou, Meng, Zhou & Huang, "Large Language Models Are Not Robust Multiple Choice Selectors" | **Venue corrected:** ICLR 2024 (spotlight), arXiv 2309.03882. Token bias toward option labels; PriDe debiasing. |
| Pezeshkpour & Hruschka, "Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions" | **Venue corrected:** arXiv 2308.11483, Findings of NAACL 2024. Reordering options shifts scores by about 13–85%. |
| Longpre, Perisetla, Chen, Ramesh, DuBois & Singh (EMNLP 2021), "Entity-Based Knowledge Conflicts in Question Answering" | Correct (not re-checked). Models over-rely on memorised knowledge. |

## 5. Hallucination taxonomy for framing

From memory; verify before citing.

- Huang et al. (2023), "A Survey on Hallucination in Large Language Models".
- Ji et al. (2023), "Survey of Hallucination in Natural Language Generation".

Both separate factuality hallucination from faithfulness hallucination. Namesake bleed fits as an
unsupported, prior-driven attribution: content about the person that is grounded neither in the
input nor in any knowledge about that person.
