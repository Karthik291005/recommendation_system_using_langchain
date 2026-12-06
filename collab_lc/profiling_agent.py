"""Researcher Profiling Agent: one structured profile per researcher.

Also builds the sparse author x paper weight matrix W (rows sum to 1) that the
NLP, Trend and Explainability agents use to aggregate paper-level information
into author-level information. Recent papers and papers with a higher yearly
citation rate weigh more.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import AgentRunnable


class ProfilingAgent(AgentRunnable):
    name = "ProfilingAgent"

    def run(self, state: dict) -> dict:
        papers, authors, pa, edges = (state[k] for k in ("papers", "authors", "paper_authors", "edges"))
        ref_year = self.cfg.cutoff_year or int(papers["year"].max())

        paper_index = {p: i for i, p in enumerate(papers["paper_id"])}
        author_index = {a: i for i, a in enumerate(authors["author_id"])}

        # ---- per-paper weight: recency decay x (1 + log citation rate) ----
        age = (ref_year - papers["year"]).clip(lower=0).to_numpy()
        recency = 0.5 ** (age / self.cfg.recency_half_life)
        cite_rate = np.log1p(papers["citations"].to_numpy() / (age + 1.0))
        paper_weight = recency * (1.0 + cite_rate)

        rows = pa["author_id"].map(author_index).to_numpy()
        cols = pa["paper_id"].map(paper_index).to_numpy()
        M = sp.csr_matrix((paper_weight[cols], (rows, cols)),
                          shape=(len(authors), len(papers)))
        rs = np.asarray(M.sum(axis=1)).ravel()
        W = sp.diags(1.0 / np.maximum(rs, 1e-12)) @ M          # rows sum to 1

        # ---- profile fields ----
        pa_w = pa.copy()
        pa_w["w"] = paper_weight[cols]
        pa_w["w"] = pa_w["w"] / pa_w.groupby("author_id")["w"].transform("sum")
        pa_w = pa_w.merge(papers[["paper_id", "venue", "keywords", "domains", "citations"]],
                          on="paper_id", how="left")

        def top_weighted(col, n, split=False):
            d = pa_w[["author_id", col, "w"]].copy()
            if split:
                d[col] = d[col].str.split("; ")
                d = d.explode(col)
            d = d[d[col].notna() & (d[col] != "")]
            g = d.groupby(["author_id", col])["w"].sum().reset_index()
            g = g.sort_values(["author_id", "w"], ascending=[True, False])
            g = g.groupby("author_id").head(n)
            return g.groupby("author_id")[col].agg(list)

        top_venues = top_weighted("venue", 3)
        top_kw = top_weighted("keywords", 10, split=True)
        top_dom = top_weighted("domains", 3, split=True)

        def h_index(c):
            c = sorted(c, reverse=True)
            return sum(1 for i, v in enumerate(c, 1) if v >= i)

        h = pa_w.groupby("author_id")["citations"].agg(h_index)

        deg = pd.concat([edges["author_a"], edges["author_b"]]).value_counts()

        prof = authors.copy()
        prof["h_index"] = prof["author_id"].map(h).fillna(0).astype(int)
        prof["n_coauthors"] = prof["author_id"].map(deg).fillna(0).astype(int)
        prof["top_venues"] = prof["author_id"].map(top_venues)
        prof["top_keywords"] = prof["author_id"].map(top_kw)
        prof["domains"] = prof["author_id"].map(top_dom)
        for c in ("top_venues", "top_keywords", "domains"):
            prof[c] = prof[c].apply(lambda v: v if isinstance(v, list) else [])
        prof["active_years"] = prof["last_year"] - prof["first_year"] + 1

        self.log.info("Profiles built for %d researchers (ref year %d)", len(prof), ref_year)
        return {
            "profiles": prof, "W": W, "paper_weight": paper_weight,
            "paper_index": paper_index, "author_index": author_index, "ref_year": ref_year,
        }

    @staticmethod
    def profile_dict(profiles: pd.DataFrame, author_id: str) -> dict:
        r = profiles[profiles["author_id"] == author_id].iloc[0]
        return {
            "author_id": author_id, "name": r["name"], "affiliation": r["affiliation"],
            "n_papers": int(r["n_papers"]), "active_years": [int(r["first_year"]), int(r["last_year"])],
            "total_citations": int(r["total_citations"]), "h_index": int(r["h_index"]),
            "n_coauthors": int(r["n_coauthors"]), "top_venues": r["top_venues"],
            "top_keywords": r["top_keywords"], "domains": r["domains"],
        }
