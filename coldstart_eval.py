"""Sanity check for cold start: pretend an existing researcher is new.

Query text = their top keywords only (what a newcomer would type). The researcher is excluded
by name. Hit = a real co-author (from the dataset graph) appears in the top-K, which measures
whether the cold-start ranking lands in the person's real neighbourhood. Also reports
same-community hit rate (looser) against a random-candidate baseline.
"""
import logging, sys
import numpy as np
from collab_lc import CollabPipeline, Config

logging.disable(logging.CRITICAL)
K = 10
coord = CollabPipeline(Config()).build()
cs, net, st = coord.agents["coldstart"], coord.agents["network"], coord.state
prof = st["profiles"]
rng = np.random.default_rng(42)
test = prof[(prof["n_papers"] >= 3) & (prof["n_coauthors"] >= 2) & (prof["top_keywords"].map(len) >= 4)]
test = test.sample(min(300, len(test)), random_state=42)

hit_co = hit_comm = n = 0
rand_comm = 0
for r in test.itertuples():
    text = ", ".join(r.top_keywords[:8])
    try:
        rec, _ = cs.recommend_new(r.name, text, k=K, explain=False)
    except ValueError:
        continue
    if rec.empty:
        continue
    G = net.G
    co = set(G[r.author_id])
    comm = net.community[r.author_id]
    ids = rec["author_id"].tolist()
    hit_co += any(i in co for i in ids)
    hit_comm += any(net.community[i] == comm for i in ids)
    pool_ids = [a for a, ok in zip(st["authors"]["author_id"], coord.agents["recommendation"].pool) if ok]
    rand = rng.choice(pool_ids, K, replace=False)
    rand_comm += any(net.community[i] == comm for i in rand)
    n += 1
print(f"queries={n}  K={K}")
print(f"HitRate@{K} real co-author in top-K : {hit_co/n:.3f}")
print(f"HitRate@{K} same community in top-K : {hit_comm/n:.3f}   (random baseline {rand_comm/n:.3f})")
