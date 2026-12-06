"""Measure how well the RAG layer handles interests that are NOT in the dataset.

    python rag_eval.py                    # full benchmark (builds a second pipeline, ~2-3 minutes)
    python rag_eval.py --terms 40 --typos 200

Experiment A - leave-term-out  ("the topic really is absent")
    1. Pick N domain-specific words (e.g. "kubernetes") that occur in only a few papers.
    2. Remove every paper that contains any of them and build the pipeline WITHOUT those papers,
       so each word is guaranteed to be unknown to the system.
    3. Query with each word. Success = the recommended researchers work in the same research
       domain (`domains` column) as the removed papers. Reported as domain agreement@10 and compared with the
       base rate (what a random pick would give) and with the old behaviour (an error = no result).

Experiment B - typos and acronyms  (the words exist but are written differently)
    Corrupt known words / replace phrases by acronyms and measure the overlap of the top-10 with the
    top-10 of the clean query.

Outputs: outputs/rag_eval_summary.json and outputs/rag_eval_details.csv
"""
import argparse
import json
import os
import random
import re
import tempfile
from collections import Counter

import numpy as np
import pandas as pd

from collab_lc import CollabPipeline, Config
from collab_lc.rag import ALIASES, TOKEN_RE


def corrupt(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(["delete", "swap", "replace", "double"])
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "replace":
        return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def top_ids(pipe, text, k=10):
    try:
        rec = pipe.recommend_new("Eval User", text, k=k)
    except ValueError:
        return None, None
    info = pipe.last_cold_info
    return (list(rec["author_id"]) if len(rec) else []), (info.get("rag") or {}).get("coverage", "direct")


def experiment_a(cfg, n_terms, seed, out_dir):
    rng = random.Random(seed)
    full = CollabPipeline(cfg).build()
    papers = full.state["papers"]
    text = (papers["title"] + " " + papers["abstract"].fillna("") + " " + papers["keywords"].fillna("")
            + " " + papers["topics"].fillna("")).str.lower()
    df, where = Counter(), {}
    for i, t in enumerate(text):
        for w in set(re.findall(r"[a-z]{6,}", t)):
            df[w] += 1
            where.setdefault(w, []).append(i)
    vocab = {str(t) for t in full.state["vocab"] if " " not in t}
    cands = []
    for w, c in df.items():
        if 4 <= c <= 12 and w in vocab:
            doms = Counter(d.strip() for i in where[w] for d in str(papers["domains"].iat[i]).split(";") if d.strip())
            top, n = doms.most_common(1)[0]
            if n / c >= 0.6:                                   # word is specific to one research domain
                cands.append((w, top, where[w]))
    rng.shuffle(cands)
    chosen, used = [], set()
    for w, dom, rows in cands:                                 # keep the removed paper sets disjoint
        if not used & set(rows):
            chosen.append((w, dom, rows))
            used |= set(rows)
        if len(chosen) == n_terms:
            break

    raw = pd.read_csv(cfg.data_path)
    gone = papers.iloc[sorted(used)]
    # the Data Agent merges duplicate records (same DOI / title), so remove all variants of a removed paper
    ids, dois = set(gone["paper_id"]), {str(d).lower() for d in gone["doi"] if str(d) not in ("", "nan")}
    titles = {re.sub(r"\W+", " ", str(t).lower()).strip() for t in gone["title"]}
    norm = raw["paper_title"].astype(str).str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    drop = (raw["paper_id"].isin(ids) | raw["doi"].astype(str).str.lower().isin(dois) | norm.isin(titles))
    path = os.path.join(out_dir, "leave_term_out.csv")
    raw[~drop].to_csv(path, index=False)
    print(f"removed {int(drop.sum())} rows ({len(gone)} papers) so that {len(chosen)} words become unknown")

    def build(rag_on):
        c = Config(data_path=path, out_dir=os.path.join(out_dir, "rag" if rag_on else "norag"), rag_enabled=rag_on)
        return CollabPipeline(c).build(use_cache=False)

    pipe, old = build(True), build(False)
    known = pipe.agents["coldstart"].rag.uni | pipe.agents["coldstart"].rag.common
    still_known = [w for w, _, _ in chosen if w in known]
    chosen = [c for c in chosen if c[0] not in known]          # only words that are REALLY unknown now
    print(f"{len(chosen)} of the selected words are completely absent from the reduced corpus "
          f"({len(still_known)} still appeared elsewhere and were skipped)")
    prof = pipe.state["profiles"].set_index("author_id")["domains"]
    pool = pipe.agents["recommendation"].pool
    ids = pipe.agents["recommendation"].ids
    rows = []
    for w, dom, _ in chosen:
        base = np.mean([dom in prof[a] for a, ok in zip(ids, pool) if ok])
        res, cov = top_ids(pipe, w)
        try:
            old.recommend_new("Eval User", w, k=10)
            old_ok = True
        except ValueError:
            old_ok = False
        agree = float(np.mean([dom in prof[a] for a in res])) if res else 0.0
        rows.append({"term": w, "domain": dom, "old_returns_results": old_ok, "rag_returns_results": bool(res),
                     "coverage": cov, "domain_agreement@10": agree, "base_rate": base})
    return pd.DataFrame(rows)


def experiment_b(full, n_typos, seed):
    rng = random.Random(seed)
    vocab = [str(t) for t in full.state["vocab"] if " " not in t and len(t) >= 6]
    bigrams = [str(t) for t in full.state["vocab"] if " " in t and all(len(p) >= 4 for p in str(t).split())]
    rows = []
    for w in rng.sample(vocab, min(n_typos, len(vocab))):
        bad = corrupt(w, rng)
        if bad == w or bad in full.state["vocab"]:
            continue
        clean, _ = top_ids(full, w)
        noisy, cov = top_ids(full, bad)
        if clean:
            rows.append({"kind": "typo", "query": bad, "clean": w, "coverage": cov,
                         "returns_results": bool(noisy),
                         "overlap@10": len(set(clean) & set(noisy or [])) / max(len(clean), 1)})
    acr = {v: k for k, v in ALIASES.items() if " " in v and len(k) >= 2 and k.isalpha()}
    for phrase, ac in acr.items():
        clean, _ = top_ids(full, phrase)
        noisy, cov = top_ids(full, ac)
        if clean:
            rows.append({"kind": "acronym", "query": ac, "clean": phrase, "coverage": cov,
                         "returns_results": bool(noisy),
                         "overlap@10": len(set(clean) & set(noisy or [])) / max(len(clean), 1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--terms", type=int, default=60)
    ap.add_argument("--typos", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cfg = Config()
    if a.data:
        cfg.data_path = a.data
    os.makedirs(cfg.out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="rag_eval_")

    A = experiment_a(cfg, a.terms, a.seed, tmp)
    full = CollabPipeline(cfg).build()
    B = experiment_b(full, a.typos, a.seed)

    summary = {
        "A_leave_term_out": {
            "n_terms": int(len(A)),
            "old_code_returns_results": float(A["old_returns_results"].mean()),
            "rag_returns_results": float(A["rag_returns_results"].mean()),
            "domain_agreement@10_rag": round(float(A["domain_agreement@10"].mean()), 3),
            "domain_agreement@10_random_pick": round(float(A["base_rate"].mean()), 3),
            "coverage_counts": A["coverage"].value_counts().to_dict(),
        },
        "B_typos_and_acronyms": {
            k: {"n": int(len(g)), "returns_results": round(float(g["returns_results"].mean()), 3),
                "mean_overlap@10_with_clean_query": round(float(g["overlap@10"].mean()), 3)}
            for k, g in B.groupby("kind")},
    }
    print(json.dumps(summary, indent=2))
    json.dump(summary, open(os.path.join(cfg.out_dir, "rag_eval_summary.json"), "w"), indent=2)
    pd.concat([A.assign(experiment="A_leave_term_out"), B.assign(experiment="B")]).to_csv(
        os.path.join(cfg.out_dir, "rag_eval_details.csv"), index=False)


if __name__ == "__main__":
    main()
