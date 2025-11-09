import argparse, math, json, heapq, os
from typing import List, Dict, Any
from ir_core.io_utils import load_pickle
from ir_core.preprocessing import preprocess_text

def bm25_score(query_terms: List[str], index, idf_map, doc_len, N, avgdl, k1=1.2, b=0.75):
    scores = {}
    for t in query_terms:
        postings = index.get(t)
        if not postings:
            continue
        idf = idf_map.get(t, 0.0)
        for doc_id, payload in postings.items():
            tf = payload["tf"]
            dl = doc_len.get(doc_id, 0)
            denom = tf + k1 * (1 - b + b * (dl / (avgdl + 1e-9)))
            increment = idf * (tf * (k1 + 1)) / (denom + 1e-9)
            scores[doc_id] = scores.get(doc_id, 0.0) + increment
    return scores

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexdir", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    index = load_pickle(os.path.join(args.indexdir, "inverted_index.pkl"))
    with open(os.path.join(args.indexdir, "term_stats.json"), "r", encoding="utf-8") as f:
        term_stats = json.load(f)
    with open(os.path.join(args.indexdir, "doc_stats.json"), "r", encoding="utf-8") as f:
        doc_stats = json.load(f)

    idf = term_stats["idf"]
    doc_len = {int(k): v for k, v in doc_stats["doc_len"].items()}
    N = doc_stats["N"]
    avgdl = doc_stats["avgdl"]

    q_terms = preprocess_text(args.query, lowercase=True, remove_punct=True, remove_digits=False,
                              remove_stopwords=True, use_stemming=True, use_lemmatize=False,
                              min_token_len=2, max_token_len=40)

    scores = bm25_score(q_terms, index, idf, doc_len, N, avgdl, k1=1.2, b=0.75)

    # top-k
    top = heapq.nlargest(args.k, scores.items(), key=lambda x: x[1])

    # load lightweight doc metadata
    doc_meta_path = os.path.join(args.indexdir, "doc_store.jsonl")
    meta = {}
    if os.path.exists(doc_meta_path):
        with open(doc_meta_path, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                meta[int(r["doc_id"])] = r

    # print
    for rank, (doc_id, sc) in enumerate(top, 1):
        m = meta.get(doc_id, {})
        title = m.get("title", f"(doc {doc_id})")
        link = m.get("link", "")
        date = m.get("date", "")
        cat = m.get("category", "")
        print(f"{rank:2d}. doc_id={doc_id:<8} score={sc:.4f}  |  {title}  |  {date}  |  {cat}  |  {link}")

if __name__ == "__main__":
    main()
