# Person 1 — Index & Preprocessing (Starter Kit)

This folder contains **production-ready** code to build the preprocessing pipeline and inverted index for your IR course project.

It is tailored to the **news JSONL dataset** you shared (fields: `headline`, `short_description`, `category`, `authors`, `date`, `link`).

---

## What you get

- `ir_core/config.py` — Central config (paths, toggles like stemming/lemmatization, include positions, etc.).
- `ir_core/preprocessing.py` — Clean, tokenize, stopword-remove, and stem/lemmatize.
- `ir_core/io_utils.py` — Fast JSONL loader, simple persistence helpers.
- `ir_core/index.py` — Inverted index builder + statistics (DF, IDF, doc length, avgdl).
- `build_index.py` — CLI to build the index from your dataset.
- `quick_query.py` — Minimal **smoke-test** query function (lexical OR over terms + BM25 baseline) to validate the index end-to-end for your teammates.
- `requirements.txt` — Python dependencies.
- `sample.env` — Example environment variables.
- `schema.md` — Shared data structure contracts for the team.
- `LICENSE` — MIT License.

> Note: BM25 implementation in `quick_query.py` is a **baseline** so the team can test quickly.
> Person 2 (Classical Ranking Lead) will replace/extend this with the official TF‑IDF, cosine, and BM25 modules.

---

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## Build the index

Input expected: **JSONL** file (one JSON per line) with fields shown above.

```bash
python build_index.py --data news.json --outdir ./built_index
```

Artifacts created in `./built_index/`:
- `inverted_index.pkl` — token → posting list (doc_id, tf[, positions])
- `doc_stats.json` — `{"N": int, "avgdl": float, "doc_len": {doc_id:int}}`
- `term_stats.json` — `{"df":{term:int}, "idf":{term:float}}`
- `doc_store.jsonl` — minimal per-doc metadata: `doc_id, title, date, category, link`
- `config_used.json` — resolved config used for this build

---

## Smoke test

```bash
python quick_query.py --indexdir ./built_index --query "covid boosters demand"
```

Returns top documents using BM25 baseline.

---

## Team handoff

- **Person 2 (Yasin):** use `inverted_index.pkl`, `term_stats.json`, `doc_stats.json` to implement TF‑IDF (cosine) and BM25 officially.
- **Person 3 (Sai Varun):** evaluation code can consume `quick_query.py` output format to prototype; later switch to Person 2 APIs.
- **Person 4 (Megha):** the Gradio UI can call an indexing service that exposes load+query via these artifacts.

---

## Notes

- The dataset is news → there is **no natural hyperlink graph**; PageRank is **not applicable** here. If the team switches to Wikipedia, you can add a `links.jsonl` (per doc list of outlinks) and plug a PageRank function into a new `graph.py` (not included here).
- Positions can be disabled to save memory. Enable them if you plan to add phrase queries or proximity scoring.

Good luck 🚀
