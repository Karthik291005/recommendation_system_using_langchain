"""Recommendation Agent: combines all signals into a ranked list of collaborators.

score = w_sem * semantic_sim + w_net * network_proximity + w_trend * trend_alignment
      + w_comp * complementarity + w_feas * feasibility - w_pop * popularity

The formula is linear and transparent on purpose (explainability is a core claim).
Weights live in Config.weights and can be learned later (see evaluation.py).

Candidate generation = union of
  (a) top-N semantically nearest researchers (retrieved from the LangChain author vector store), and
  (b) researchers 2-3 hops away in the co-authorship graph,
then existing collaborators and the researcher themself are removed.
The final list is re-ranked with MMR so the top-K is not 10 near-duplicates.
"""
import numpy as np
import pandas as pd

from .base import AgentRunnable

FEATURE_COLS = ["semantic_sim", "network_proximity", "trend_alignment",
                "complementarity", "feasibility", "popularity"]


class RecommendationAgent(AgentRunnable):
    name = "RecommendationAgent"

    def run(self, state: dict) -> dict:
        self.state = state
        ag = state["agents"]
        self.net, self.sim = ag["network"], ag["similarity"]
        self.trend, self.opp = ag["trend"], ag["opportunity"]
        authors = state["authors"]
        self.ids = authors["author_id"].tolist()
        self.idx = state["author_index"]
        self.n_papers = authors["n_papers"].to_numpy()
        self.last_year = authors["last_year"].to_numpy()
        self.affil = authors["affiliation"].str.lower().to_numpy()
        self.pool = self.n_papers >= self.cfg.min_papers_pool
        deg = self.net.metrics["degree"].to_numpy().astype(float)
        self.pop = np.log1p(deg) / max(np.log1p(deg.max()), 1e-9)
        self.prod = np.log1p(self.n_papers) / max(np.log1p(self.n_papers.max()), 1e-9)
        self.ref_year = state["ref_year"]
        self.E = state["author_emb"]
        self.author_store = state["author_store"]
        self.log.info("Candidate pool: %d researchers with >= %d papers",
                      int(self.pool.sum()), self.cfg.min_papers_pool)
        return {}

    # ------------------------------------------------------------------ candidates
    def candidates(self, author_id, hop_map):
        cfg = self.cfg
        ia = self.idx[author_id]
        # (a) semantic candidates: vector-store retrieval restricted to the candidate pool
        top, _ = self.author_store.search_indices(self.E[ia], cfg.n_sem_candidates,
                                                  mask=self.pool, exclude=[ia])
        sem = {int(j) for j in top}

        # (b) network candidates: 2-3 hops away
        net = [(h, -self.net.G.degree(a), a) for a, h in hop_map.items()
               if h >= 2 and self.pool[self.idx[a]]]
        net = {self.idx[a] for _, _, a in sorted(net)[: cfg.max_network_candidates]}

        existing = {self.idx[a] for a, h in hop_map.items() if h == 1}
        cand = (sem | net) - existing - {ia}
        return np.array(sorted(cand), dtype=int)

    # ------------------------------------------------------------------ features
    def features(self, author_id) -> pd.DataFrame:
        """All score components for every candidate of `author_id`."""
        hop_map = self.net.neighborhood(author_id, cutoff=self.cfg.max_hop_candidates)
        cand = self.candidates(author_id, hop_map)
        return self.features_for(author_id, cand, hop_map)

    def features_for(self, author_id, cand, hop_map=None) -> pd.DataFrame:
        """Score components of `author_id` against an explicit array of candidate indices
        (used for the normal candidate set and for explaining an arbitrary pair)."""
        ia = self.idx[author_id]
        if hop_map is None:
            hop_map = self.net.neighborhood(author_id, cutoff=self.cfg.max_hop_candidates)
        if len(cand) == 0:
            return pd.DataFrame(columns=["author_id"] + FEATURE_COLS)
        cand_ids = [self.ids[j] for j in cand]

        S = self.sim.batch(ia, cand)
        O = self.opp.batch(ia, cand)
        Tr = self.trend.alignment(ia, cand)
        Nf = self.net.pair_features(author_id, cand_ids, hop_map)

        recent = np.clip(1 - (self.ref_year - self.last_year[cand]) / 8.0, 0, 1)
        same_aff = ((self.affil[cand] == self.affil[ia]) & (self.affil[ia] != "")).astype(float)
        feas = 0.5 * recent + 0.2 * self.prod[cand] + 0.3 * same_aff

        df = pd.DataFrame({
            "author_id": cand_ids,
            "name": self.state["authors"]["name"].to_numpy()[cand],
            "affiliation": self.state["authors"]["affiliation"].to_numpy()[cand],
            "n_papers": self.n_papers[cand],
            "cand_idx": cand,
            **S, **O,
            "trend_alignment": Tr["trend_alignment"], "converging": Tr["converging"],
            "feasibility": feas, "popularity": self.pop[cand],
        })
        for c in Nf.columns:
            df[c] = Nf[c].to_numpy()
        return df

    # ------------------------------------------------------------------ ranking
    def score(self, df, weights=None):
        w = weights or self.cfg.weights
        return sum(w.get(c, 0.0) * df[c].to_numpy() for c in FEATURE_COLS)

    def rank(self, df, weights=None, k=None, diversify=True) -> pd.DataFrame:
        k = k or self.cfg.top_k
        if df.empty:
            return df
        df = df.copy()
        df["score"] = self.score(df, weights)
        df = df.sort_values("score", ascending=False).reset_index(drop=True)
        if not diversify or len(df) <= 1:
            return df.head(k)

        pool = df.head(max(k * 5, 50))
        rel = pool["score"].to_numpy()
        rel = (rel - rel.min()) / max(rel.max() - rel.min(), 1e-9)
        E = self.E[pool["cand_idx"].to_numpy()]
        sim = E @ E.T
        lam = self.cfg.mmr_lambda
        chosen = [0]
        while len(chosen) < min(k, len(pool)):
            rest = [i for i in range(len(pool)) if i not in chosen]
            mmr = [lam * rel[i] - (1 - lam) * sim[i, chosen].max() for i in rest]
            chosen.append(rest[int(np.argmax(mmr))])
        out = pool.iloc[chosen].copy()
        out["rank"] = range(1, len(out) + 1)
        return out.reset_index(drop=True)

    def recommend(self, author_id, k=None, weights=None, diversify=True):
        return self.rank(self.features(author_id), weights, k, diversify)
