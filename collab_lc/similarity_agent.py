"""Similarity Agent: who works on similar things?

semantic_sim = w1 * embedding cosine
             + w2 * topic-distribution similarity (1 - Jensen-Shannon distance)
             + w3 * keyword overlap (overlap coefficient of top TF-IDF terms)
"""
import numpy as np

from .base import AgentRunnable


def js_similarity(p, Q, eps=1e-12):
    """1 - Jensen-Shannon distance (base 2) between p (K,) and each row of Q (n,K)."""
    p = np.asarray(p, float) + eps
    Q = np.asarray(Q, float) + eps
    p = p / p.sum()
    Q = Q / Q.sum(1, keepdims=True)
    M = 0.5 * (p[None, :] + Q)
    kl_pm = (p[None, :] * np.log2(p[None, :] / M)).sum(1)
    kl_qm = (Q * np.log2(Q / M)).sum(1)
    jsd = np.clip(0.5 * kl_pm + 0.5 * kl_qm, 0, 1)
    return 1.0 - np.sqrt(jsd)


class SimilarityAgent(AgentRunnable):
    name = "SimilarityAgent"

    def run(self, state: dict) -> dict:
        self.E = state["author_emb"]
        self.T = state["author_topics"]
        self.term_sets = [set(idx.tolist()) for idx, _ in state["author_terms"]]
        return {}

    def embedding_scores(self, ia):
        """cosine of author ia against ALL authors (embeddings are unit length)."""
        return self.E @ self.E[ia]

    def batch(self, ia: int, ib: np.ndarray) -> dict:
        emb = np.clip(self.E[ib] @ self.E[ia], 0, 1)
        topic = js_similarity(self.T[ia], self.T[ib])
        sa = self.term_sets[ia]
        kw = np.array([len(sa & self.term_sets[j]) / max(1, min(len(sa), len(self.term_sets[j])))
                       for j in ib])
        c = self.cfg
        sem = (c.sim_w_embedding * emb + c.sim_w_topic * topic + c.sim_w_keyword * kw)
        sem = sem / (c.sim_w_embedding + c.sim_w_topic + c.sim_w_keyword)
        return {"emb_sim": emb, "topic_sim": topic, "keyword_overlap": kw, "semantic_sim": sem}
