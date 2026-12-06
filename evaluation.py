"""Temporal-split evaluation, baselines, ablation and learned weights (LangChain pipeline).

Protocol
  1. Build the whole pipeline using ONLY papers <= cutoff (no leakage).
  2. Ground truth = researcher pairs that never co-authored <= cutoff but DO
     co-author for the first time in (cutoff, cutoff + horizon].
  3. For each researcher with at least one such future collaborator, rank
     candidates and check how many true future collaborators are recovered.

Methods compared: random, popularity, network-only, text-only, the full system
(with / without MMR diversification), one-component-removed ablations and
weights learned by logistic regression (5-fold cross-fitted over queries).

NOTE: the dataset is a sample of CS papers, so a pair is only a "positive" if
BOTH of their future papers are in the sample. Absolute numbers will be low;
what matters is the comparison between methods.
"""
import copy
import logging
import zlib
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from collab_lc.data_agent import DataAgent
from collab_lc.pipeline import CollabPipeline
from collab_lc.recommendation_agent import FEATURE_COLS

log = logging.getLogger("Evaluation")
KS = (5, 10, 20)


# ------------------------------------------------------------------ metrics
def _rel_vector(ranked, pos, k):
    return np.array([1.0 if r in pos else 0.0 for r in ranked[:k]] + [0.0] * max(0, k - len(ranked)))


def query_metrics(ranked, pos, k, E=None, pop=None):
    rel = _rel_vector(ranked, pos, k)
    hits = rel.sum()
    prec = hits / k
    rec = hits / len(pos)
    hit = float(hits > 0)
    cum = np.cumsum(rel) / np.arange(1, k + 1)
    ap = (cum * rel).sum() / min(len(pos), k)
    dcg = (rel / np.log2(np.arange(2, k + 2))).sum()
    idcg = (1.0 / np.log2(np.arange(2, min(len(pos), k) + 2))).sum()
    out = {"precision": prec, "recall": rec, "hit_rate": hit, "map": ap, "ndcg": dcg / idcg}
    if E is not None and len(ranked) > 1:
        S = E @ E.T
        n = len(ranked[:k])
        out["diversity"] = 1.0 - (S.sum() - np.trace(S)) / max(n * (n - 1), 1)
    if pop is not None and len(ranked):
        out["novelty"] = 1.0 - float(np.mean(pop))
    return out


def bootstrap_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


# ------------------------------------------------------------------ ground truth
def build_ground_truth(data_state, coord, cutoff, horizon, min_pool):
    pa = data_state["paper_authors"]
    test = pa[(pa["year"] > cutoff) & (pa["year"] <= cutoff + horizon)]
    train_edges = {tuple(sorted(e)) for e in coord.state["graph"].edges()}
    idx = coord.state["author_index"]
    n_papers = coord.state["authors"]["n_papers"].to_numpy()
    positives = {}
    import itertools
    for _, g in test.groupby("paper_id"):
        ids = sorted(set(g["author_id"]))
        for a, b in itertools.combinations(ids, 2):
            if a in idx and b in idx and (a, b) not in train_edges \
                    and n_papers[idx[a]] >= min_pool and n_papers[idx[b]] >= min_pool:
                positives.setdefault(a, set()).add(b)
                positives.setdefault(b, set()).add(a)
    return positives


# ------------------------------------------------------------------ main
def run_evaluation(cfg, cutoff=2021, horizon=3, min_pool=1, max_queries=400, save=True):
    data_state = DataAgent(cfg).run({})
    tcfg = copy.deepcopy(cfg)
    tcfg.cutoff_year = cutoff
    tcfg.min_papers_pool = min_pool
    coord = CollabPipeline(tcfg).build(data_state=data_state, use_cache=False)
    rec = coord.agents["recommendation"]
    net, sim = coord.agents["network"], coord.agents["similarity"]

    positives = build_ground_truth(data_state, coord, cutoff, horizon, min_pool)
    queries = sorted(positives)
    rng = np.random.default_rng(cfg.random_state)
    if len(queries) > max_queries:
        queries = sorted(rng.choice(queries, max_queries, replace=False).tolist())
    n_pairs = sum(len(v) for v in positives.values()) // 2
    log.info("cutoff=%d horizon=%d: %d positive pairs, %d query researchers (pool >= %d papers: %d)",
             cutoff, horizon, n_pairs, len(queries), min_pool, int(rec.pool.sum()))

    # ---- features for every query (computed once, reused by all methods) ----
    feats, reach = {}, []
    for q in queries:
        df = rec.features(q)
        feats[q] = df
        cand = set(df["author_id"]) if len(df) else set()
        reach.append(np.mean([p in cand for p in positives[q]]))
    log.info("Candidate-generation recall ceiling: %.3f", np.mean(reach))

    pool_idx = np.where(rec.pool)[0]
    ids = np.array(rec.ids)
    deg = net.metrics["degree"].to_numpy()

    # ---- learned weights, cross-fitted over queries ----
    learned_rank = _learned_rankings(feats, positives, queries, cfg.random_state)

    methods = {}

    def universe(q):
        mask = np.zeros(len(ids), bool)
        mask[pool_idx] = True
        mask[rec.idx[q]] = False
        for nb in net.G[q]:
            mask[rec.idx[nb]] = False
        return np.where(mask)[0]

    def rank_random(q):
        u = universe(q)
        return ids[np.random.default_rng(zlib.crc32(q.encode())).choice(u, 20, replace=False)].tolist()

    def rank_pop(q):
        u = universe(q)
        return ids[u[np.argsort(-deg[u])[:20]]].tolist()

    def rank_text(q):
        u = universe(q)
        s = sim.embedding_scores(rec.idx[q])[u]
        return ids[u[np.argsort(-s)[:20]]].tolist()

    def rank_net(q):
        df = feats[q]
        df = df[df["hops"].isin([2, 3])]
        return df.sort_values(["network_proximity", "adamic_adar"], ascending=False)["author_id"].tolist()[:20]

    def rank_full(q, w=None, diversify=False):
        r = rec.rank(feats[q], weights=w, k=20, diversify=diversify)
        return r["author_id"].tolist() if len(r) else []

    methods["random"] = rank_random
    methods["popularity"] = rank_pop
    methods["network_only"] = rank_net
    methods["text_only"] = rank_text
    methods["full_system_no_mmr"] = lambda q: rank_full(q)
    methods["full_system_with_mmr"] = lambda q: rank_full(q, diversify=True)
    for comp in FEATURE_COLS:
        w = {k: (0.0 if k == comp else v) for k, v in cfg.weights.items()}
        methods[f"ablation_without_{comp}"] = (lambda q, w=w: rank_full(q, w))
    methods["learned_weights_cv"] = lambda q: learned_rank.get(q, [])

    pop_norm = rec.pop
    rows, per_query = [], {}
    for name, fn in methods.items():
        acc = {(m, k): [] for m in ("precision", "recall", "hit_rate", "map", "ndcg",
                                     "diversity", "novelty") for k in KS}
        for q in queries:
            ranked = fn(q)
            for k in KS:
                sel = ranked[:k]
                E = rec.E[[rec.idx[x] for x in sel]] if sel else None
                pv = pop_norm[[rec.idx[x] for x in sel]] if sel else None
                m = query_metrics(ranked, positives[q], k, E, pv)
                for key, v in m.items():
                    acc[(key, k)].append(v)
        per_query[name] = acc
        row = {"method": name}
        for (m, k), v in acc.items():
            row[f"{m}@{k}"] = float(np.mean(v)) if v else np.nan
        lo, hi = bootstrap_ci(acc[("hit_rate", 10)])
        row["hit_rate@10_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        lo, hi = bootstrap_ci(acc[("ndcg", 10)])
        row["ndcg@10_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)

    res = pd.DataFrame(rows)
    show = ["method", "precision@10", "recall@10", "hit_rate@10", "hit_rate@10_ci",
            "map@10", "ndcg@10", "ndcg@10_ci", "diversity@10", "novelty@10"]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\nEvaluation | cutoff {cutoff}, horizon {horizon}y | {len(queries)} queries | "
          f"{n_pairs} future pairs | candidate recall ceiling {np.mean(reach):.3f}\n")
    print(res[show].round(4).to_string(index=False))

    lw = _learned_weights_table(feats, positives, queries, cfg)
    print("\nLearned weights (logistic regression on all queries, for inspection only):")
    print(lw.round(3).to_string(index=False))

    if save:
        os.makedirs(cfg.out_dir, exist_ok=True)
        res.to_csv(os.path.join(cfg.out_dir, f"evaluation_results_{cutoff}.csv"), index=False)
        lw.to_csv(os.path.join(cfg.out_dir, f"learned_weights_{cutoff}.csv"), index=False)
    return res


# ------------------------------------------------------------------ learned weights
def _xy(feats, positives, qs):
    X, y = [], []
    for q in qs:
        df = feats[q]
        if df.empty:
            continue
        X.append(df[FEATURE_COLS].to_numpy())
        y.append(df["author_id"].isin(positives[q]).to_numpy().astype(int))
    return (np.vstack(X), np.concatenate(y)) if X else (None, None)


def _learned_rankings(feats, positives, queries, seed, folds=5):
    out = {}
    order = np.random.default_rng(seed).permutation(len(queries))
    parts = np.array_split(order, folds)
    for f in range(folds):
        test_q = [queries[i] for i in parts[f]]
        train_q = [queries[i] for j, p in enumerate(parts) if j != f for i in p]
        X, y = _xy(feats, positives, train_q)
        if X is None or y.sum() == 0:
            continue
        clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, y)
        for q in test_q:
            df = feats[q]
            if df.empty:
                out[q] = []
                continue
            s = clf.decision_function(df[FEATURE_COLS].to_numpy())
            out[q] = df["author_id"].to_numpy()[np.argsort(-s)[:20]].tolist()
    return out


def _learned_weights_table(feats, positives, queries, cfg):
    X, y = _xy(feats, positives, queries)
    if X is None or y.sum() == 0:
        return pd.DataFrame({"feature": FEATURE_COLS, "learned_coef": np.nan})
    clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, y)
    return pd.DataFrame({"feature": FEATURE_COLS, "hand_set_weight": [cfg.weights[c] for c in FEATURE_COLS],
                         "learned_coef": clf.coef_[0]})
