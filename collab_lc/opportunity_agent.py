"""Opportunity Agent: complementary-expertise collaboration opportunities.

"Complementary" is defined formally as three ingredients, all in [0, 1]:

1. moderate_overlap : bell curve on the topic cosine. Zero overlap = no common
   ground; near-total overlap = nothing new to learn from each other.
2. gap_coverage     : mutual expertise gap. Let core(X) be the topics that make
   up >= opp_core_share of X's interests. B_gain = share of B's core mass that
   lies in topics A barely touches (and vice versa for A_gain).
   gap = sqrt(A_gain * B_gain), so BOTH must bring something. It is boosted
   slightly when A's interest in those topics is already growing.
3. bridging         : they sit in different communities / are bridge nodes.

complementarity = weighted geometric mean  moderate^0.4 * gap^0.4 * bridging^0.2
"""
import numpy as np

from .base import AgentRunnable, l1_normalize


class OpportunityAgent(AgentRunnable):
    name = "OpportunityAgent"

    def run(self, state: dict) -> dict:
        self.T = state["author_topics"]
        self.trend = state["agents"]["trend"]
        self.net = state["agents"]["network"]
        self.ids = state["authors"]["author_id"].tolist()
        self.bridge = self.net.metrics["bridging"].to_numpy()
        self.comm = np.array([self.net.community[a] for a in self.ids])
        return {}

    def batch(self, ia: int, ib: np.ndarray) -> dict:
        c = self.cfg
        pa, PB = self.T[ia], self.T[ib]
        tau = c.opp_core_share

        # 1. moderate overlap
        cos = (PB @ pa) / (np.linalg.norm(pa) * np.maximum(np.linalg.norm(PB, axis=1), 1e-12))
        moderate = np.exp(-0.5 * ((cos - c.opp_mu) / c.opp_sigma) ** 2)

        # 2. mutual gap coverage
        core_b = PB >= tau
        core_a = pa >= tau
        b_brings = (PB * (core_b & (pa[None, :] < tau / 2))).sum(1)      # B's mass A lacks
        a_brings = (pa[None, :] * (core_a[None, :] & (PB < tau / 2))).sum(1)
        gap = np.sqrt(np.clip(b_brings, 0, 1) * np.clip(a_brings, 0, 1))
        gap_mask = core_b & (pa[None, :] < tau / 2)
        grow = np.maximum(self.trend.slope[ia], 0)[None, :] * gap_mask
        growth = np.clip(grow.sum(1) / 0.05, 0, 1)
        gap = np.clip(gap * (0.85 + 0.15 * growth), 0, 1)

        # 3. bridging
        diff = (self.comm[ib] != self.comm[ia]).astype(float)
        bridging = 0.5 * diff + 0.25 * self.bridge[ia] + 0.25 * self.bridge[ib]

        eps = 1e-3
        comp = np.exp(0.4 * np.log(moderate + eps) + 0.4 * np.log(gap + eps)
                      + 0.2 * np.log(bridging + eps))
        return {"topic_cosine": cos, "moderate_overlap": moderate, "gap_coverage": gap,
                "bridging": bridging, "complementarity": np.clip(comp, 0, 1)}

    def complementary_topics(self, ia, ib, n=2):
        """Topics where B is strong and A is weak (ids, B's share)."""
        tau = self.cfg.opp_core_share
        pa, pb = self.T[ia], self.T[ib]
        mask = (pb >= tau) & (pa < tau / 2)
        order = [t for t in np.argsort(-pb) if mask[t]]
        return [(int(t), float(pb[t])) for t in order[:n]]
