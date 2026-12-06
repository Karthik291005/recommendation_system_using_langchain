"""Trend Agent: how each researcher's topic interests evolve over time.

Years are grouped into windows of cfg.window_years, counted backwards from the
reference year so the last window is always complete. For every researcher we
compute the topic distribution per window, a per-topic slope (rising/falling),
a "recent interests" vector and an "early interests" vector.
"""
import numpy as np
import scipy.sparse as sp

from .base import AgentRunnable, l1_normalize


def _cos_rows(A, B, eps=1e-12):
    na = np.maximum(np.linalg.norm(A, axis=1), eps)
    nb = np.maximum(np.linalg.norm(B, axis=1), eps)
    return (A * B).sum(1) / (na * nb)


class TrendAgent(AgentRunnable):
    name = "TrendAgent"

    def run(self, state: dict) -> dict:
        papers, W = state["papers"], state["W"]
        PT = state["paper_topics"]
        ref = state["ref_year"]
        wy = self.cfg.window_years
        A, K = W.shape[0], PT.shape[1]

        idx_back = ((ref - papers["year"].to_numpy()) // wy).astype(int)
        n_win = int(idx_back.max()) + 1
        win = (n_win - 1) - idx_back                       # 0 = oldest window
        self.n_win, self.window_years = n_win, wy
        self.window_labels = [
            f"{ref - (n_win - w) * wy + 1}-{ref - (n_win - 1 - w) * wy}" for w in range(n_win)]

        T_w = np.zeros((A, n_win, K))
        has = np.zeros((A, n_win), dtype=bool)
        for w in range(n_win):
            mask = (win == w).astype(float)
            Wm = W @ sp.diags(mask)
            rs = np.asarray(Wm.sum(axis=1)).ravel()
            has[:, w] = rs > 0
            T_w[:, w, :] = (Wm @ PT) / np.maximum(rs, 1e-12)[:, None]

        tv = np.arange(n_win, dtype=float)
        cnt = has.sum(1)
        m = has[:, :, None].astype(float)
        tmean = (has * tv).sum(1) / np.maximum(cnt, 1)
        ymean = (T_w * m).sum(1) / np.maximum(cnt, 1)[:, None]
        dt = (tv[None, :] - tmean[:, None]) * has
        num = (dt[:, :, None] * (T_w - ymean[:, None, :]) * m).sum(1)
        den = (dt ** 2).sum(1)
        slope = np.where(den[:, None] > 0, num / np.maximum(den, 1e-9)[:, None], 0.0)

        ar = np.arange(A)
        last = np.where(has, tv[None, :], -1).max(1).astype(int)
        first = np.where(has, tv[None, :], 1e9).min(1).astype(int)
        first = np.where(cnt > 0, first, 0)
        prev = np.clip(last - 1, 0, None)
        prev_ok = (last - 1 >= 0) & has[ar, prev]
        recent = T_w[ar, np.clip(last, 0, None)] + 0.5 * prev_ok[:, None] * T_w[ar, prev]
        self.recent = l1_normalize(recent)
        self.early = T_w[ar, first]
        self.slope = slope
        self.n_active_windows = cnt
        self.T_w = T_w

        # corpus-level topic growth (which topics are rising overall?)
        share = np.zeros((n_win, K))
        for w in range(n_win):
            sel = win == w
            if sel.any():
                share[w] = PT[sel].mean(0)
        gtv = tv - tv.mean()
        self.global_share = share
        self.global_slope = (gtv[:, None] * (share - share.mean(0))).sum(0) / max((gtv ** 2).sum(), 1e-9)
        self.rising_topic = self.global_slope > np.percentile(self.global_slope, 70)
        return {"trend_recent": self.recent, "trend_slope": slope, "trend_windows": self.window_labels}

    # ---------- batch API for the Recommendation Agent ----------
    def alignment(self, ia: int, ib: np.ndarray):
        """Trend alignment of researcher ia with each candidate in ib (int array).

        alignment = 0.6 * cos(recent interests) + 0.4 * cos(rising-topic vectors)
        (falls back to recent interests only when a slope cannot be estimated).
        `converging` = their recent interests are closer than their early ones."""
        ra = np.repeat(self.recent[ia][None, :], len(ib), 0)
        rb = self.recent[ib]
        cos_recent = _cos_rows(ra, rb)

        pa = np.maximum(self.slope[ia], 0)
        pb = np.maximum(self.slope[ib], 0)
        na, nb = np.linalg.norm(pa), np.linalg.norm(pb, axis=1)
        ok = (na > 0) & (nb > 0) & (self.n_active_windows[ia] >= 2) & (self.n_active_windows[ib] >= 2)
        slope_cos = np.where(ok, (pb @ pa) / np.maximum(na * nb, 1e-12), 0.0)
        align = np.where(ok, 0.6 * cos_recent + 0.4 * slope_cos, cos_recent)

        ea = np.repeat(self.early[ia][None, :], len(ib), 0)
        cos_early = _cos_rows(ea, self.early[ib])
        both = (self.n_active_windows[ia] >= 2) & (self.n_active_windows[ib] >= 2)
        converging = both & (cos_recent - cos_early > 0.05)
        return {"trend_alignment": np.clip(align, 0, 1), "converging": converging}

    def rising_topics(self, i, n=3, min_share=0.05):
        s = self.slope[i]
        cand = [t for t in np.argsort(-s) if s[t] > 1e-4 and self.recent[i][t] >= min_share]
        return cand[:n]
