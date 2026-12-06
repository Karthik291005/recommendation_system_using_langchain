"""LangChain plumbing shared by every agent.

* `AgentRunnable`  - an agent is a LangChain `Runnable[dict, dict]`: it reads the shared
                     pipeline state and returns ONLY the new entries it produced.
* `stage(...)`     - runs one or several agents on the same state (in parallel through
                     `RunnableParallel`) and merges their outputs back into the state, so
                     stages can be chained with the LCEL `|` operator.
"""
import logging
import time
from typing import Any, Optional

import numpy as np
from langchain_core.runnables import (Runnable, RunnableConfig, RunnableLambda,
                                      RunnableParallel, RunnablePassthrough)


class AgentRunnable(Runnable[dict, dict]):
    """Base class of all agents. Subclasses implement `run(state) -> dict`."""
    name = "BaseAgent"

    def __init__(self, cfg):
        self.cfg = cfg
        self.log = logging.getLogger(self.name)
        self.last_seconds = 0.0

    def run(self, state: dict) -> dict:
        raise NotImplementedError

    def __getstate__(self):
        """Do not pickle the pipeline state an agent may hold (the pipeline re-attaches it on load)."""
        d = dict(self.__dict__)
        d.pop("state", None)
        return d

    # ---- Runnable interface (gives .batch/.ainvoke/.with_config/tracing for free) ----
    def invoke(self, input: dict, config: Optional[RunnableConfig] = None, **kwargs: Any) -> dict:
        t = time.perf_counter()
        out = self.run(input)
        self.last_seconds = round(time.perf_counter() - t, 2)
        self.log.info("finished in %.1fs", self.last_seconds)
        return out


def _merge(state: dict) -> dict:
    state = dict(state)
    delta = state.pop("_delta")
    for part in delta.values():
        state.update(part)
    return state


def stage(*agents: AgentRunnable, label: Optional[str] = None) -> Runnable:
    """state -> state + outputs of all `agents` (run concurrently when more than one)."""
    parallel = RunnableParallel({a.name: a for a in agents})
    name = label or "+".join(a.name for a in agents)
    return (RunnablePassthrough.assign(_delta=parallel)
            | RunnableLambda(_merge, name=f"merge[{name}]")).with_config(run_name=f"stage[{name}]")


# ---------- small numeric helpers shared by several agents ----------
def l2_normalize(M, eps=1e-12):
    M = np.asarray(M, dtype=float)
    if M.ndim == 1:
        return M / max(np.linalg.norm(M), eps)
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), eps)


def l1_normalize(M, eps=1e-12):
    M = np.asarray(M, dtype=float)
    if M.ndim == 1:
        return M / max(M.sum(), eps)
    return M / np.maximum(M.sum(axis=1, keepdims=True), eps)


def cosine_batch(a, B, eps=1e-12):
    """cosine between vector a (d,) and each row of B (n,d)."""
    a = np.asarray(a, float)
    B = np.asarray(B, float)
    na = max(np.linalg.norm(a), eps)
    nb = np.maximum(np.linalg.norm(B, axis=1), eps)
    return (B @ a) / (na * nb)


def dedupe_terms(terms):
    """Drop a unigram when a kept bigram already contains it."""
    terms = list(terms)
    multi = [t for t in terms if " " in t]
    out = []
    for t in terms:
        if " " not in t and any(t in m.split() for m in multi):
            continue
        out.append(t)
    return out
