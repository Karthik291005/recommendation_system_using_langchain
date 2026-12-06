"""CollabPipeline: the LangChain orchestrator (replaces the hand-written Coordinator).

The whole system is ONE LCEL graph. Every agent is a `Runnable`; stages that do not depend
on each other run concurrently through `RunnableParallel`:

    init | Data | cutoff | Profiling | [NLP || Network] | [Trend || Similarity]
         | Opportunity | Recommendation | [Explainability || ColdStart]

    graph = pipe.build_graph()           # a regular LangChain Runnable
    state = graph.invoke({})             # tracing (LangSmith), callbacks, .with_config ... all work

After `build()` the object offers the query interface (search / profile / recommend /
recommend_new / explain_pair / retrieval).
"""
import difflib
import hashlib
import json
import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from langchain_core.runnables import Runnable, RunnableLambda

from .base import stage
from .coldstart_agent import ColdStartAgent
from .config import Config
from .data_agent import DataAgent
from .explainability_agent import ExplainabilityAgent, explanation_chain
from .llm import get_llm
from .network_agent import NetworkAgent
from .nlp_agent import NLPAgent
from .opportunity_agent import OpportunityAgent
from .profiling_agent import ProfilingAgent
from .rag import RagPaperRetriever
from .recommendation_agent import RecommendationAgent
from .similarity_agent import SimilarityAgent
from .textnorm import normalize_interest
from .trend_agent import TrendAgent

log = logging.getLogger("CollabPipeline")
_DATA_KEYS = ("long", "papers", "authors", "paper_authors", "edges", "data_report", "data_summary")
_NOT_CACHED = ("long", "tfidf")                     # large and not needed at query time


class CollabPipeline:
    def __init__(self, cfg: Config = None, llm=None):
        self.cfg = cfg or Config()
        self._llm = llm
        self._llm_resolved = llm is not None
        self.state, self.timings, self.data_state = {}, {}, None
        self.last_facts, self.last_cold_info, self.last_rag_info = {}, {}, None
        self.agents = self._make_agents()
        self._chain_cache = (None, None)

    def _make_agents(self):
        c = self.cfg
        return {
            "data": DataAgent(c), "profiling": ProfilingAgent(c), "nlp": NLPAgent(c),
            "network": NetworkAgent(c), "trend": TrendAgent(c), "similarity": SimilarityAgent(c),
            "opportunity": OpportunityAgent(c), "recommendation": RecommendationAgent(c),
            "explainability": ExplainabilityAgent(c), "coldstart": ColdStartAgent(c),
        }

    # ================================================================== LCEL graph
    def build_graph(self, data_state: dict = None) -> Runnable:
        a = self.agents
        init = RunnableLambda(
            lambda _: {"data_path": self.cfg.data_path, "agents": self.agents}, name="init_state")
        if data_state is None:
            data = stage(a["data"])
        else:                                        # evaluation: reuse one cleaning pass
            data = RunnableLambda(lambda s: {**s, **data_state}, name="reuse_clean_data")
        cutoff = RunnableLambda(self._apply_cutoff, name="temporal_cutoff")
        return (init | data | cutoff
                | stage(a["profiling"])
                | stage(a["nlp"], a["network"])
                | stage(a["trend"], a["similarity"])
                | stage(a["opportunity"])
                | stage(a["recommendation"])
                | stage(a["explainability"], a["coldstart"]))

    def _apply_cutoff(self, state: dict) -> dict:
        """Only papers <= cutoff are visible to every later agent (leakage-free evaluation)."""
        state = dict(state)
        self.data_state = {k: state[k] for k in _DATA_KEYS if k in state}
        if self.cfg.cutoff_year:
            state.update(DataAgent.restrict_to_year(state["long"], self.cfg.cutoff_year))
        return state

    # ================================================================== build / cache
    def _cache_path(self):
        h = hashlib.md5((json.dumps(self.cfg.cache_dict(), sort_keys=True, default=str)
                         + str(os.path.getmtime(self.cfg.data_path))).encode()).hexdigest()[:10]
        os.makedirs(os.path.join(self.cfg.out_dir, "cache"), exist_ok=True)
        tag = self.cfg.cutoff_year or "all"
        return os.path.join(self.cfg.out_dir, "cache", f"lc_pipeline_{tag}_{h}.joblib")

    def build(self, data_state: dict = None, use_cache: bool = True):
        """Run (or load from cache) the full LCEL pipeline."""
        cache = self._cache_path() if (use_cache and data_state is None) else None
        if cache and os.path.exists(cache):
            blob = joblib.load(cache)
            self.state, self.agents, self.timings = blob["state"], blob["agents"], blob["timings"]
            self.state["agents"] = self.agents
            for ag in self.agents.values():          # agents that read the state lazily at query time
                ag.state = self.state
            log.info("Loaded pipeline from cache %s", cache)
            return self

        graph = self.build_graph(data_state)
        state = graph.invoke({}, config={"run_name": "collab-recsys-build"})
        if data_state is not None:
            self.data_state = data_state
        self.timings = {k: ag.last_seconds for k, ag in self.agents.items()}
        self.state = state
        if cache:
            slim = {k: (None if k in _NOT_CACHED else v) for k, v in state.items()}
            joblib.dump({"state": slim, "agents": self.agents, "timings": self.timings}, cache)
        self._save_artifacts()
        return self

    def _save_artifacts(self):
        out = self.cfg.out_dir
        os.makedirs(out, exist_ok=True)
        s = self.state
        p = s["profiles"].copy()
        for c in ("top_venues", "top_keywords", "domains"):
            p[c] = p[c].map(lambda v: "; ".join(v))
        tag = self.cfg.cutoff_year or "all"
        p.to_csv(os.path.join(out, f"researcher_profiles_{tag}.csv"), index=False)
        s["net_metrics"].to_csv(os.path.join(out, f"network_metrics_{tag}.csv"), index=False)
        pd.DataFrame({"topic": range(len(s["topic_labels"])), "label": s["topic_labels"]}).to_csv(
            os.path.join(out, f"topics_{tag}.csv"), index=False)

    # ================================================================== LLM / chains
    @property
    def llm(self):
        if not self._llm_resolved:
            self._llm = get_llm(self.cfg) if self.cfg.use_llm_explanations else None
            self._llm_resolved = True
        return self._llm

    def use_llm(self, on: bool = True):
        """Switch LLM-written explanations on (model resolved lazily) or off (template text)."""
        self.cfg.use_llm_explanations = on
        self._llm, self._llm_resolved = None, False
        return self

    def set_llm(self, llm):
        self._llm, self._llm_resolved = llm, True
        return self

    @property
    def rag_llm(self):
        """Chat model used to understand out-of-vocabulary interests (only when an LLM is enabled)."""
        return self.llm if self.cfg.rag_use_llm else None

    @property
    def explain_chain(self) -> Runnable:
        llm = self.llm
        if self._chain_cache[0] is not llm or self._chain_cache[1] is None:
            self._chain_cache = (llm, explanation_chain(llm))
        return self._chain_cache[1]

    def _write_texts(self, items):
        """items = [{"facts":..., "template":...}] -> explanation texts (batched LCEL call)."""
        if not items:
            return []
        return self.explain_chain.batch(items, config={"max_concurrency": self.cfg.llm_concurrency})

    # ================================================================== retrieval (LangChain)
    @property
    def paper_retriever(self):
        """LangChain retriever over papers; understands words that are not in the dataset (RAG)."""
        return RagPaperRetriever(pipeline=self, k=5)

    @property
    def researcher_retriever(self):
        return self.state["author_store"].as_retriever(search_kwargs={"k": 5})

    def resolve_interest(self, text: str) -> dict:
        """How the system understands a free-text interest (RAG): coverage, repaired words,
        dataset terms it was mapped to and the papers that grounded it."""
        q = self.agents["coldstart"].build_query(text, llm=self.rag_llm)
        self.last_rag_info = ColdStartAgent.rag_summary(q.get("rag"))
        return self.last_rag_info or {"coverage": "direct", "note": ""}

    def find_researchers_by_topic(self, text: str, k: int = 8):
        """Semantic search over researchers for ANY free text - unknown words are resolved by RAG."""
        q = self.agents["coldstart"].build_query(text, llm=self.rag_llm)
        self.last_rag_info = ColdStartAgent.rag_summary(q.get("rag"))
        if q.get("empty"):
            return []
        store = self.state["author_store"]
        top, sc = store.search_indices(q["emb"], k)
        return [{**store.documents[int(i)].metadata, "score": round(float(s), 3)} for i, s in zip(top, sc)]

    # ================================================================== query interface
    def search_authors(self, query: str, n: int = 10) -> pd.DataFrame:
        a = self.state["authors"]
        q = normalize_interest(query, acronyms=False)
        hit = a[a["name"].str.casefold().str.contains(q, regex=False)]
        if hit.empty:
            close = difflib.get_close_matches(q, a["name"].str.casefold().tolist(), n=n, cutoff=0.6)
            hit = a[a["name"].str.casefold().isin(close)]
        return hit.sort_values("n_papers", ascending=False).head(n)[
            ["author_id", "name", "affiliation", "n_papers", "first_year", "last_year"]]

    def find_author(self, query: str) -> str:
        if query in self.state["author_index"]:
            return query
        a = self.state["authors"]
        exact = a[a["name"].str.casefold() == normalize_interest(query, acronyms=False)]
        if len(exact):
            if len(exact) > 1:
                log.warning("%d researchers named '%s'; using the one with most papers", len(exact), query)
            return exact.sort_values("n_papers", ascending=False)["author_id"].iat[0]
        sug = self.search_authors(query, 5)
        if len(sug):
            raise ValueError(f"No exact match for '{query}'. Did you mean:\n{sug.to_string(index=False)}")
        raise ValueError(f"No researcher found for '{query}'")

    def profile(self, query: str) -> dict:
        return ProfilingAgent.profile_dict(self.state["profiles"], self.find_author(query))

    def recommend(self, query: str, k: int = None, explain: bool = True, weights: dict = None):
        """Top-k collaborators (DataFrame, explanation in column 'explanation')."""
        aid = self.find_author(query)
        rec = self.agents["recommendation"].recommend(aid, k=k, weights=weights)
        self.last_facts = {}
        if explain and not rec.empty:
            ex = self.agents["explainability"]
            facts = [ex.facts(aid, row) for _, row in rec.iterrows()]
            texts = self._write_texts([{"facts": f, "template": ex.template_text(f)} for f in facts])
            for (_, row), f in zip(rec.iterrows(), facts):
                self.last_facts[row["author_id"]] = f
            rec["explanation"] = texts
        rec.insert(0, "query_author_id", aid)
        return rec

    def recommend_new(self, name: str, interests: str, k: int = None, weights: dict = None):
        """Cold start: a researcher who is NOT in the dataset (name + interest text)."""
        rec, info = self.agents["coldstart"].recommend_new(name, interests, k=k, weights=weights,
                                                           llm=self.rag_llm)
        if self.llm is not None and not rec.empty and "explanation" in rec:
            items = [{"facts": info["facts"][r["author_id"]], "template": r["explanation"]}
                     for _, r in rec.iterrows()]
            rec["explanation"] = self._write_texts(items)
        self.last_cold_info = info
        return rec

    def explain_pair(self, researcher: str, other: str) -> dict:
        """Why (or why not) would these two researchers collaborate? Works for ANY pair."""
        a, b = self.find_author(researcher), self.find_author(other)
        if a == b:
            raise ValueError("Choose two different researchers.")
        ra = self.agents["recommendation"]
        df = ra.features_for(a, np.array([ra.idx[b]]))
        df["score"] = ra.score(df)
        row = df.iloc[0]
        ex = self.agents["explainability"]
        f = ex.facts(a, row)
        text = self._write_texts([{"facts": f, "template": ex.template_text(f)}])[0]
        return {"facts": f, "explanation": text}
