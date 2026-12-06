"""Cold-Start Agent: collaborator recommendations for a researcher who is NOT in the dataset.

Input : a name plus free text describing their interests (domains, keywords, and/or
        pasted abstracts). Nothing else.
Output: ranked collaborators with a score, a relative weight, per-component contributions
        and an explanation built from facts only.

How it works
  1. The text is projected into the SAME spaces the pipeline already fitted
     (TF-IDF -> LSA embedding, NMF topic mixture, TF-IDF terms).
  2. Short inputs ("human computer interaction") are expanded with pseudo-relevance
     feedback (Rocchio): the closest papers are RETRIEVED from the LangChain paper vector
     store and blended into the query so a two-word domain still lands in the right region.
  3. Candidates are retrieved from the LangChain author vector store (pool only) and
     compared with the query using the same SimilarityAgent formula as the normal pipeline.
  4. Signals that need a publication history cannot be computed and are switched off, and
     the remaining hand-set weights are renormalised:
       semantic_sim       always available
       trend_alignment    stated interests vs the candidate's recent interests
       feasibility        candidate recency / productivity
       popularity         penalty, unchanged
       network_proximity  off (needs the person's co-authors)
       complementarity    off (needs the person's own topic profile over time)
  5. Ranking and MMR diversification reuse RecommendationAgent.rank().
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from .base import AgentRunnable, cosine_batch, dedupe_terms, l2_normalize
from .rag import InterestRAG
from .recommendation_agent import FEATURE_COLS
from .similarity_agent import js_similarity
from .textnorm import normalize_interest

COMPONENTS = ["semantic_sim", "network_proximity", "trend_alignment",
              "complementarity", "feasibility", "popularity"]


def _name_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[-.]", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]", "", s).split())


class ColdStartAgent(AgentRunnable):
    name = "ColdStartAgent"

    def run(self, state: dict) -> dict:
        self.state = state
        ag = state["agents"]
        self.nlp, self.net, self.trend = ag["nlp"], ag["network"], ag["trend"]
        self.sim, self.rec = ag["similarity"], ag["recommendation"]
        self.authors = state["authors"]
        self.idx = state["author_index"]
        self.E, self.T = state["author_emb"], state["author_topics"]
        self.PE, self.PT = state["paper_emb"], state["paper_topics"]
        self.paper_store, self.author_store = state["paper_store"], state["author_store"]
        self.papers = state["papers"]
        self.vocab = state["vocab"]
        self.name_keys = self.authors["name"].map(_name_key).to_numpy()
        # RAG layer: lets interests whose words are NOT in the dataset still find the closest research areas
        self.rag = (InterestRAG(self.cfg).fit(self.papers, self.vocab, self.nlp, self.paper_store,
                                              self.PT, state["topic_labels"])
                    if self.cfg.rag_enabled else None)
        return {}

    # ------------------------------------------------------------------ query profile
    def build_query(self, interests: str, prf_papers: int = 15, prf_beta: float = 0.7, llm=None):
        """Project free text into the fitted spaces and expand it with pseudo-relevance feedback.

        Words the dataset knows take the original path (identical results as before). If some words are
        unknown (typos, acronyms, topics not in the dataset) the RAG resolver retrieves related papers from
        the corpus and uses them, instead of failing. Returns {"empty": True, "rag": ...} only when the
        text cannot be related to anything (e.g. gibberish)."""
        text = normalize_interest(interests)             # case / width / whitespace insensitive
        if not text:
            raise ValueError("Give at least one domain, keyword or abstract in `interests`.")
        rag = self.rag.resolve(text, llm=llm) if self.rag is not None else None
        if rag is not None and rag["coverage"] == "none":
            return {"empty": True, "rag": rag, "text": text}
        query_text = rag["grounded_text"] if rag is not None else text

        emb, topics, X = self.nlp.transform_text(query_text)
        n_terms = int(X.nnz)
        use_rag_fb = rag is not None and len(rag["paper_idx"]) > 0
        if n_terms == 0 and not use_rag_fb:
            raise ValueError(
                "None of the words in `interests` exist in the dataset vocabulary. "
                "Use more specific research terms (e.g. 'federated learning, edge computing').")

        # Rocchio expansion: the fewer terms the user gave, the more feedback we need
        beta = prf_beta if n_terms < 40 else prf_beta / 2
        if use_rag_fb:                                       # feedback papers come from the RAG retrieval
            top, paper_sim = rag["paper_idx"][:prf_papers], rag["paper_w"][:prf_papers]
            if n_terms == 0 or np.linalg.norm(emb) == 0:     # nothing literal to keep: centroid only
                emb, topics, beta = np.zeros_like(emb), np.zeros_like(topics), 1.0
        else:
            top, paper_sim = self.paper_store.search_indices(emb, prf_papers)   # retrieval step
        w = np.clip(paper_sim, 0, None) + 1e-9
        w = w / w.sum()
        emb_x = l2_normalize(emb + beta * (w @ self.PE[top]))
        topics_x = topics + beta * (w @ self.PT[top])
        topics_x = topics_x / topics_x.sum()

        s, e = X.indptr[0], X.indptr[1]
        t_idx, t_val = X.indices[s:e], X.data[s:e]
        order = np.argsort(-t_val)[: self.cfg.top_terms_per_author]
        return {
            "emb": emb_x, "topics": topics_x, "term_idx": t_idx[order], "term_val": t_val[order],
            "term_set": set(t_idx[order].tolist()), "n_terms": n_terms,
            "feedback_papers": top, "text": text, "rag": rag,
        }

    @staticmethod
    def rag_summary(rag):
        """JSON-friendly view of the RAG result (no arrays)."""
        if not rag:
            return None
        keys = ("coverage", "note", "found_words", "alias_map", "corrected_words", "unresolved_words",
                "expansion_terms", "retrieved", "closest_topics", "llm_used", "strength")
        return {k: rag[k] for k in keys}

    # ------------------------------------------------------------------ features
    def cold_weights(self, weights):
        """Hand-set weights restricted to the signals that exist, rescaled so positive mass is unchanged."""
        w = dict(weights or self.cfg.weights)
        avail = {"semantic_sim", "trend_alignment", "feasibility", "popularity"}
        pos_total = sum(v for v in w.values() if v > 0)
        pos_avail = sum(v for k, v in w.items() if k in avail and v > 0)
        scale = pos_total / max(pos_avail, 1e-9)
        return {k: (v * scale if k in avail else 0.0) for k, v in w.items()}

    def features(self, q, exclude_name=""):
        rec, cfg = self.rec, self.cfg
        allowed = rec.pool.copy()
        if exclude_name:
            allowed &= self.name_keys != _name_key(exclude_name)
        top, _ = self.author_store.search_indices(q["emb"], cfg.n_sem_candidates, mask=allowed)
        if len(top) == 0:
            return pd.DataFrame(columns=["author_id"] + FEATURE_COLS)
        cand = np.array(sorted(int(j) for j in top), dtype=int)

        emb = np.clip(self.E[cand] @ q["emb"], 0, 1)
        topic = js_similarity(q["topics"], self.T[cand])
        qs = q["term_set"]
        kw = np.array([len(qs & self.sim.term_sets[j]) / max(1, min(len(qs), len(self.sim.term_sets[j])))
                       for j in cand])
        c = cfg
        sem = (c.sim_w_embedding * emb + c.sim_w_topic * topic + c.sim_w_keyword * kw)
        sem /= (c.sim_w_embedding + c.sim_w_topic + c.sim_w_keyword)

        trend = np.clip(cosine_batch(q["topics"], self.trend.recent[cand]), 0, 1)
        recent = np.clip(1 - (rec.ref_year - rec.last_year[cand]) / 8.0, 0, 1)
        feas = 0.7 * recent + 0.3 * rec.prod[cand]

        return pd.DataFrame({
            "author_id": [rec.ids[j] for j in cand],
            "name": self.authors["name"].to_numpy()[cand],
            "affiliation": self.authors["affiliation"].to_numpy()[cand],
            "n_papers": rec.n_papers[cand], "cand_idx": cand,
            "emb_sim": emb, "topic_sim": topic, "keyword_overlap": kw, "semantic_sim": sem,
            "network_proximity": np.zeros(len(cand)), "trend_alignment": trend,
            "complementarity": np.zeros(len(cand)), "feasibility": feas,
            "popularity": rec.pop[cand],
        })

    # ------------------------------------------------------------------ explanation
    def explain(self, q, row, name):
        ib = int(row["cand_idx"])
        tb, wb = self.state["author_terms"][ib]
        cand_terms = dict(zip(tb.tolist(), wb.tolist()))
        shared = sorted(set(q["term_idx"].tolist()) & set(cand_terms),
                        key=lambda t: -(cand_terms[t] * q["term_val"][list(q["term_idx"]).index(t)]))
        shared_terms = dedupe_terms([self.vocab[t] for t in shared[:12]])[:5]
        prof = self.state["profiles"].iloc[ib]

        s, e = self.state["W"].indptr[ib], self.state["W"].indptr[ib + 1]
        pidx = self.state["W"].indices[s:e]
        evidence = []
        if len(pidx):
            sims = self.PE[pidx] @ q["emb"]
            for j in np.argsort(-sims)[:2]:
                p = self.papers.iloc[pidx[j]]
                evidence.append({"title": p["title"], "year": int(p["year"]), "venue": p["venue"]})

        shared_topic = None
        both = np.minimum(q["topics"], self.T[ib])
        t = int(np.argmax(both))
        if both[t] >= 0.05:
            shared_topic = ", ".join(self.state["topic_labels"][t].split(", ")[:3])

        facts = {
            "researcher": name, "recommended": row["name"], "affiliation": row["affiliation"],
            "recommended_papers": int(row["n_papers"]), "recommended_h_index": int(prof["h_index"]),
            "shared_terms": shared_terms, "shared_topic": shared_topic,
            "their_top_keywords": list(prof["top_keywords"][:5]), "similar_papers": evidence,
        }
        parts = [f"{row['name']}" + (f" ({row['affiliation']})" if row["affiliation"] else "")
                 + f" is recommended for {name}."]
        mapped = bool(q.get("rag")) and q["rag"]["coverage"] in ("related", "closest")
        stated = "Your interests, mapped to the closest areas in the dataset," if mapped else "The stated interests"
        if shared_terms:
            lvl = "strongly" if row["semantic_sim"] >= 0.5 else "partly"
            parts.append(f"{stated} {lvl} overlap with their work on "
                         f"{', '.join(shared_terms[:3])} (semantic similarity {row['semantic_sim']:.2f}).")
        elif shared_topic:
            parts.append(f"{stated} overlap with their topic area: {shared_topic}.")
        if row["trend_alignment"] >= 0.4:
            parts.append("Their recent publications are in the same direction.")
        if evidence:
            parts.append(f"Related paper: \"{evidence[0]['title']}\" ({evidence[0]['year']}).")
        return facts, " ".join(parts)

    # ------------------------------------------------------------------ public API
    def recommend_new(self, name, interests, k=None, weights=None, explain=True, llm=None):
        """Recommend collaborators for a researcher who is not in the dataset.

        `name` is only a label for the output (and is used to exclude a dataset researcher
        with the same name). It does not affect the scores.
        Returns (DataFrame, info dict). The frame has score, relative_weight and one
        `contrib_<component>` column per active signal (weight x feature)."""
        k = k or self.cfg.top_k
        q = self.build_query(interests, self.cfg.cold_prf_papers, self.cfg.cold_prf_beta, llm=llm)
        w = self.cold_weights(weights)
        if q.get("empty"):                                   # text could not be related to any research area
            info = {"name": name, "name_in_dataset": False, "query_terms_matched": 0,
                    "weights_used": {c: 0.0 for c in COMPONENTS}, "inactive_signals": [],
                    "expanded_with_feedback_papers": 0, "rag": self.rag_summary(q["rag"]),
                    "message": q["rag"]["note"]}
            return pd.DataFrame(), info

        df = self.features(q, exclude_name=name)
        existing = self.authors["name"].map(_name_key).eq(_name_key(name)).any()
        info = {
            "name": name, "name_in_dataset": bool(existing), "query_terms_matched": q["n_terms"],
            "weights_used": {c: round(w.get(c, 0.0), 4) for c in COMPONENTS},
            "inactive_signals": [c for c in COMPONENTS if w.get(c, 0.0) == 0.0 and c != "popularity"],
            "expanded_with_feedback_papers": len(q["feedback_papers"]),
            "rag": self.rag_summary(q.get("rag")),
        }
        if info["rag"] and info["rag"]["coverage"] in ("related", "closest"):
            info["message"] = info["rag"]["note"]
        if df.empty:
            return df, info

        out = self.rec.rank(df, w, k).reset_index(drop=True)
        out["rank"] = range(1, len(out) + 1)
        for c in COMPONENTS:
            if w.get(c, 0.0) != 0.0:
                out[f"contrib_{c}"] = w[c] * out[c]
        top = max(float(out["score"].max()), 1e-9)
        out["relative_weight"] = (out["score"] / top).clip(lower=0)
        if explain:
            facts, texts = {}, []
            for _, r in out.iterrows():
                f, t = self.explain(q, r, name)
                facts[r["author_id"]] = f
                texts.append(t)
            out["explanation"] = texts
            info["facts"] = facts
        out.insert(0, "query_name", name)
        return out, info
