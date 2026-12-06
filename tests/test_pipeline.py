"""Smoke tests on a small random sample of the real dataset.

    COLLAB_DATA=data/research_collaboration_dataset.csv pytest -q tests
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from langchain_core.messages import AIMessage                      # noqa: E402
from langchain_core.runnables import Runnable                      # noqa: E402

from collab_lc import CollabPipeline, Config                       # noqa: E402
from fakes import BrokenChatModel, ScriptedChatModel    # noqa: E402

DATA = os.getenv("COLLAB_DATA", "data/research_collaboration_dataset.csv")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="dataset not found (set COLLAB_DATA)")


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    cfg = Config(data_path=DATA, sample_papers=1200, out_dir=str(tmp_path_factory.mktemp("out")))
    return CollabPipeline(cfg).build(use_cache=False)


@pytest.fixture(scope="module")
def author(pipe):
    a = pipe.state["authors"]
    return a.sort_values("n_papers", ascending=False)["name"].iat[0]


def test_agents_are_runnables(pipe):
    assert all(isinstance(a, Runnable) for a in pipe.agents.values())
    assert isinstance(pipe.build_graph(), Runnable)


def test_embeddings_and_vector_store(pipe):
    emb, store = pipe.state["embedder"], pipe.state["paper_store"]
    v = emb.embed_query("graph neural networks")
    assert len(v) == store.vectors.shape[1] and abs(np.linalg.norm(v) - 1) < 1e-6
    docs = store.as_retriever(search_kwargs={"k": 3}).invoke("wireless networks")
    assert len(docs) == 3 and "title" in docs[0].metadata
    top, sc = pipe.state["author_store"].search_indices(v, 5)
    assert len(top) == 5 and np.all(np.diff(sc) <= 1e-9)


def test_recommend_excludes_self_and_coauthors(pipe, author):
    rec = pipe.recommend(author, k=5)
    aid = rec["query_author_id"].iat[0]
    assert 0 < len(rec) <= 5 and aid not in set(rec["author_id"])
    assert not set(rec["author_id"]) & set(pipe.state["graph"][aid])
    assert rec["explanation"].str.len().min() > 20


def test_cold_start(pipe):
    rec = pipe.recommend_new("Nobody Atall", "federated learning, edge computing, wireless networks", k=5)
    assert len(rec) > 0 and rec["relative_weight"].iat[0] == pytest.approx(1.0)
    assert pipe.last_cold_info["inactive_signals"] == ["network_proximity", "complementarity"]
    # text that cannot be related to anything is no longer an exception: empty result + guidance
    rec = pipe.recommend_new("X", "zzzzqqq xxyyzz")
    assert rec.empty and pipe.last_cold_info["message"]


def test_explain_pair(pipe, author):
    other = pipe.recommend(author, k=1, explain=False)["name"].iat[0]
    out = pipe.explain_pair(author, other)
    assert out["facts"]["recommended"] == other and out["explanation"]


def test_llm_explanations_and_fallback(pipe, author):
    pipe.set_llm(ScriptedChatModel(script=[AIMessage(content="LLM TEXT")]))
    assert set(pipe.recommend(author, k=3)["explanation"]) == {"LLM TEXT"}
    pipe.set_llm(BrokenChatModel())                       # fails -> deterministic template
    rec = pipe.recommend(author, k=3)
    assert rec["explanation"].str.contains("is recommended for").all()
    pipe.set_llm(None)


# ----------------------------------------------------------------------------- RAG: unknown interests
def test_rag_direct_path_is_unchanged(pipe):
    pipe.recommend_new("N", "federated learning, edge computing, wireless networks", k=3)
    assert pipe.last_cold_info["rag"]["coverage"] == "direct" and pipe.last_cold_info["rag"]["note"] == ""


def test_rag_unknown_word_still_returns_results(pipe):
    rec = pipe.recommend_new("N", "flarbnitzwidget distributed computing", k=5)
    rag = pipe.last_cold_info["rag"]
    assert len(rec) > 0
    assert rag["coverage"] in ("related", "closest") and "flarbnitzwidget" in rag["unresolved_words"]
    assert rag["note"] and rag["retrieved"]


def test_rag_acronym_and_typo_are_repaired(pipe):
    rec = pipe.recommend_new("N", "NLP", k=3)
    assert len(rec) > 0 and pipe.last_cold_info["rag"]["alias_map"] == {"nlp": "natural language processing"}
    rec = pipe.recommend_new("N", "distribted computng", k=3)
    rag = pipe.last_cold_info["rag"]
    assert len(rec) > 0 and rag["coverage"] == "corrected" and rag["corrected_words"]


def test_rag_gibberish_gives_guidance_not_an_error(pipe):
    rec = pipe.recommend_new("N", "qqqzzzx wwvvkkj")
    info = pipe.last_cold_info
    assert rec.empty and info["rag"]["coverage"] == "none" and "main areas" in info["message"]
    assert pipe.find_researchers_by_topic("qqqzzzx wwvvkkj") == []


def test_rag_topic_search_and_retriever_handle_unknown_words(pipe):
    hits = pipe.find_researchers_by_topic("flarbnitzwidget distributed computing", 5)
    assert len(hits) == 5 and "author_id" in hits[0]
    docs = pipe.paper_retriever.invoke("flarbnitzwidget distributed computing")
    assert len(docs) == 5 and "title" in docs[0].metadata


def test_rag_llm_rewrite_is_grounded_in_the_dataset(pipe):
    """The chat model may only contribute terms that exist in the dataset vocabulary."""
    rewrite = AIMessage(content="TERMS: distributed computing; cloud computing; unicornquantumgoat\n"
                                "TITLE: Scheduling distributed computing workloads in the cloud")
    ground = AIMessage(content=json.dumps({
        "statement": "x", "terms": ["distributed computing", "unicornquantumgoat"],
        "verdict": "related", "note": "Mapped to distributed computing."}))
    pipe.set_llm(ScriptedChatModel(script=[rewrite, ground, AIMessage(content="EXPL")]))
    try:
        rec = pipe.recommend_new("N", "flarbnitzwidget", k=3)
        rag = pipe.last_cold_info["rag"]
        assert len(rec) > 0 and rag["llm_used"]
        assert "unicornquantumgoat" not in " ".join(rag["expansion_terms"])      # hallucination filtered
        assert any("distributed" in t or "cloud" in t for t in rag["expansion_terms"])
        assert "Mapped to distributed computing." in rag["note"]
    finally:
        pipe.set_llm(None)


def test_rag_llm_failure_falls_back_to_extractive(pipe):
    pipe.set_llm(BrokenChatModel())
    try:
        rec = pipe.recommend_new("N", "flarbnitzwidget distributed computing", k=3)
        assert len(rec) > 0 and not pipe.last_cold_info["rag"]["llm_used"]
    finally:
        pipe.set_llm(None)


# ----------------------------------------------------------------------------- research-domain casing
CASINGS = ["artificial intelligence", "Artificial intelligence", "Artificial Intelligence",
           "ARTIFICIAL INTELLIGENCE", "aRtIfIcIaL iNtElLiGeNcE", "  ARTIFICIAL \t INTELLIGENCE  ",
           "\uff21rtificial Intelligence"]


def test_normalize_interest():
    from collab_lc.textnorm import normalize_interest
    assert {normalize_interest(c) for c in CASINGS} == {"artificial intelligence"}
    assert normalize_interest("A.I., N.L.P.") == "ai, nlp" and normalize_interest(None) == ""
    assert normalize_interest("J.R. Smith", acronyms=False) == "j.r. smith"


@pytest.mark.parametrize("domain", ["artificial intelligence", "machine learning", "NLP", "kubernetes microservices"])
def test_research_domain_is_case_insensitive(pipe, domain):
    """Every casing of a research domain must give the same (non-empty) ranking."""
    variants = [domain, domain.title(), domain.upper(), domain.capitalize(), domain.swapcase()]
    base = pipe.recommend_new("N", variants[0], k=5)
    base_cov = pipe.last_cold_info["rag"]["coverage"]
    assert len(base) > 0
    for v in variants[1:]:
        rec = pipe.recommend_new("N", v, k=5)
        assert list(rec["author_id"]) == list(base["author_id"]), v
        assert pipe.last_cold_info["rag"]["coverage"] == base_cov, v
    hits = [[h["author_id"] for h in pipe.find_researchers_by_topic(v, 5)] for v in variants]
    assert all(h == hits[0] for h in hits) and hits[0]
