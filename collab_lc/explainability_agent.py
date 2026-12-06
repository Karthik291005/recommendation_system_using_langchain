"""Explainability Agent: human-readable reasons for each recommendation.

Every explanation is generated from structured facts taken directly from the
other agents' outputs (shared keywords, network path, topic gaps, trends,
similar papers). The default writer is a template, so nothing can be invented.
Optionally a LangChain chat model rephrases the facts into smoother prose through
`explanation_chain(llm)`: prompt | llm | parser, with the template as fallback.
"""
import json
import logging

import numpy as np
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from .base import AgentRunnable, dedupe_terms


_log = logging.getLogger("ExplainabilityAgent")
_warned = set()


def _short(label, n=3):
    return ", ".join(label.split(", ")[:n])


class ExplainabilityAgent(AgentRunnable):
    name = "ExplainabilityAgent"

    def run(self, state: dict) -> dict:
        self.state = state
        ag = state["agents"]
        self.net, self.trend, self.opp = ag["network"], ag["trend"], ag["opportunity"]
        self.idx = state["author_index"]
        self.prof = state["profiles"]
        self.vocab = state["vocab"]
        self.terms = state["author_terms"]
        self.labels = state["topic_labels"]
        self.AT = state["author_topics"]
        self.E, self.PE = state["author_emb"], state["paper_emb"]
        self.W = state["W"]
        self.papers = state["papers"]
        self.names = self.net.names
        return {}

    # ------------------------------------------------------------ structured facts
    def facts(self, query_id, row) -> dict:
        ia, ib = self.idx[query_id], self.idx[row["author_id"]]
        pa, pb = self.prof.iloc[ia], self.prof.iloc[ib]

        kw_b = set(pb["top_keywords"])
        shared_kw = [k for k in pa["top_keywords"] if k in kw_b][:5]

        ta, wa = self.terms[ia]
        tb, wb = self.terms[ib]
        wa_d, wb_d = dict(zip(ta, wa)), dict(zip(tb, wb))
        common = sorted(set(wa_d) & set(wb_d), key=lambda t: -(wa_d[t] * wb_d[t]))
        shared_terms = dedupe_terms([self.vocab[t] for t in common[:12]])[:5]

        both = np.minimum(self.AT[ia], self.AT[ib])
        shared_topics = [self.labels[t] for t in np.argsort(-both)[:2] if both[t] >= 0.05]

        comp_topics = [{"topic": _short(self.labels[t]), "share_of_their_work": round(s, 2)}
                       for t, s in self.opp.complementary_topics(ia, ib, 2)]

        rising_b = self.trend.rising_topics(ib, 2)
        rising_a = set(self.trend.rising_topics(ia, 3))
        both_rising = [_short(self.labels[t]) for t in rising_b if t in rising_a]

        path = self.net.shortest_path_names(query_id, row["author_id"])
        facts = {
            "researcher": pa["name"], "recommended": pb["name"],
            "recommended_affiliation": pb["affiliation"],
            "recommended_papers": int(pb["n_papers"]), "recommended_h_index": int(pb["h_index"]),
            "shared_keywords": shared_kw, "shared_terms": shared_terms,
            "shared_topics": [_short(s) for s in shared_topics],
            "complementary_topics": comp_topics,
            "recommended_rising_topics": [_short(self.labels[t]) for t in rising_b],
            "both_rising_topics": both_rising,
            "interests_converging": bool(row.get("converging", False)),
            "hops": int(row["hops"]) if row["hops"] < 99 else None,
            "network_path": path,
            "common_collaborators": self.net.common_collaborators(query_id, row["author_id"]),
            "same_community": bool(row["same_community"]),
            "same_affiliation": bool(pa["affiliation"] and pa["affiliation"].lower() == pb["affiliation"].lower()),
            "similar_papers": self._evidence(ia, ib),
            "scores": {k: round(float(row[k]), 3) for k in
                       ("semantic_sim", "network_proximity", "trend_alignment",
                        "complementarity", "feasibility") if k in row},
            "final_score": round(float(row["score"]), 3) if "score" in row else None,
        }
        return facts

    def _evidence(self, ia, ib, n=2):
        s, e = self.W.indptr[ib], self.W.indptr[ib + 1]
        pidx = self.W.indices[s:e]
        if len(pidx) == 0:
            return []
        sims = self.PE[pidx] @ self.E[ia]
        out = []
        for j in np.argsort(-sims)[:n]:
            p = self.papers.iloc[pidx[j]]
            out.append({"title": p["title"], "year": int(p["year"]), "venue": p["venue"]})
        return out

    # ------------------------------------------------------------ text writers
    def template_text(self, f) -> str:
        parts = [f"{f['recommended']}" + (f" ({f['recommended_affiliation']})" if f["recommended_affiliation"] else "")
                 + f" is recommended for {f['researcher']}."]
        sc = f["scores"]
        topics = f["shared_keywords"][:3] or f["shared_terms"][:3]
        if topics:
            lvl = "strongly" if sc.get("semantic_sim", 0) >= 0.5 else "partly"
            parts.append(f"Their work {lvl} overlaps on {', '.join(topics)} (semantic similarity {sc.get('semantic_sim', 0):.2f}).")
        elif f["shared_topics"]:
            parts.append(f"Their work overlaps on the topic area: {f['shared_topics'][0]}.")

        if f["hops"] == 2 and f["common_collaborators"]:
            parts.append(f"They have not published together, but both work with {', '.join(f['common_collaborators'])} (2 hops apart).")
        elif f["hops"] == 3 and f["network_path"]:
            parts.append("They have not published together; the co-authorship path is " + " → ".join(f["network_path"]) + ".")
        elif f["hops"] is None:
            parts.append("They are in separate parts of the co-authorship network, so this would be a genuinely new connection.")

        if f["complementary_topics"]:
            t = f["complementary_topics"][0]["topic"]
            parts.append(f"They bring complementary expertise in {t}, an area where {f['researcher']} has published little.")
        if f["both_rising_topics"]:
            parts.append(f"Both have growing activity in {f['both_rising_topics'][0]}.")
        elif f["interests_converging"]:
            parts.append("Their research interests have been moving closer over time.")
        elif f["recommended_rising_topics"]:
            parts.append(f"Their recent work is growing in {f['recommended_rising_topics'][0]}.")
        if f["same_affiliation"]:
            parts.append("They share an affiliation, which makes collaboration easier to start.")
        if f["similar_papers"]:
            p = f["similar_papers"][0]
            parts.append(f"Related paper: \"{p['title']}\" ({p['year']}).")
        return " ".join(parts)

    def explain(self, query_id, row, chain=None) -> dict:
        """facts + text for one recommendation (text from `chain`, or the template)."""
        f = self.facts(query_id, row)
        tpl = self.template_text(f)
        text = chain.invoke({"facts": f, "template": tpl}) if chain is not None else tpl
        return {"facts": f, "text": text}


# ---------------------------------------------------------------- LCEL explanation chain
EXPLAIN_SYSTEM = (
    "You explain research-collaboration recommendations to a researcher. Write 3-4 clear sentences "
    "using ONLY the facts in the JSON. Never add facts, names, numbers, venues or paper titles that "
    "are not in the JSON. Mention the strongest reasons first and keep a neutral, factual tone.")


def explanation_chain(llm=None):
    """Runnable: {"facts": dict, "template": str} -> explanation text.

        facts -> JSON -> ChatPromptTemplate -> chat model -> StrOutputParser
                                   \\__ .with_fallbacks([template writer])

    Without an LLM (or if the call fails) the deterministic template text is returned,
    so an explanation can never contain invented facts by default.
    """
    def write_template(x):
        err = x.get("error")                       # filled in by with_fallbacks(exception_key=...)
        if err is not None and repr(err)[:80] not in _warned:
            _warned.add(repr(err)[:80])
            _log.warning("LLM explanation failed (%s: %s); using the template text instead.",
                         type(err).__name__, str(err)[:200])
        return x["template"]

    template_writer = RunnableLambda(write_template, name="template_writer")
    if llm is None:
        return template_writer
    prompt = ChatPromptTemplate.from_messages([
        ("system", EXPLAIN_SYSTEM),
        ("human", "Facts (JSON):\n{facts_json}")])
    llm_chain = (
        RunnableLambda(lambda x: {"facts_json": json.dumps(x["facts"], ensure_ascii=False, default=str)},
                       name="facts_to_json")
        | prompt | llm | StrOutputParser()
        | RunnableLambda(lambda t: t.strip(), name="strip"))
    return llm_chain.with_fallbacks([template_writer], exception_key="error")
