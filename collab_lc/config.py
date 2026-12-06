"""Central configuration for the LangChain multi-agent collaboration recommender."""
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional


@dataclass
class Config:
    # ---- paths ----
    data_path: str = "data/research_collaboration_dataset.csv"
    out_dir: str = "outputs"

    # ---- temporal cutoff ----
    # None = use all papers. An int (e.g. 2021) = only papers <= that year are
    # visible to every agent (used for leakage-free evaluation).
    cutoff_year: Optional[int] = None
    random_state: int = 42
    sample_papers: Optional[int] = None      # dev/test only: keep a random subset of papers

    # ---- Data Agent ----
    min_abstract_words: int = 20
    drop_repository_records: bool = True     # repository deposit dates make years unreliable
    merge_duplicate_authors: bool = True     # same name + shared affiliation + never co-authors
    min_title_chars_for_dedup: int = 25

    # ---- Profiling Agent ----
    recency_half_life: float = 4.0           # years; a paper's weight halves every 4 years

    # ---- NLP Agent ----
    embedding_backend: str = "tfidf_lsa"     # "tfidf_lsa" (offline) or "huggingface" (SPECTER etc.)
    hf_model: str = "sentence-transformers/allenai-specter"
    lsa_dims: int = 128
    n_topics: int = 30
    top_terms_per_author: int = 30

    # ---- Network Agent ----
    betweenness_samples: int = 200

    # ---- Trend Agent ----
    window_years: int = 3

    # ---- Similarity Agent (semantic_sim = weighted mix) ----
    sim_w_embedding: float = 0.5
    sim_w_topic: float = 0.3
    sim_w_keyword: float = 0.2

    # ---- Opportunity Agent ----
    opp_mu: float = 0.30                     # "moderate overlap" centre (topic cosine)
    opp_sigma: float = 0.20
    opp_core_share: float = 0.12             # topic share above which a topic is "core"

    # ---- Recommendation Agent ----
    min_papers_pool: int = 2                 # candidates need >= this many papers
    n_sem_candidates: int = 300
    max_hop_candidates: int = 3
    max_network_candidates: int = 300
    mmr_lambda: float = 0.8                  # 1.0 = pure relevance, lower = more diversity
    top_k: int = 10
    weights: Dict[str, float] = field(default_factory=lambda: {
        "semantic_sim": 0.35,
        "network_proximity": 0.20,
        "trend_alignment": 0.15,
        "complementarity": 0.15,
        "feasibility": 0.10,
        "popularity": -0.05,                 # negative = popularity-bias penalty
    })

    # ---- Cold-Start Agent (researchers not in the dataset) ----
    cold_prf_papers: int = 15                # papers retrieved for pseudo-relevance feedback
    cold_prf_beta: float = 0.7               # weight of the feedback centroid for short inputs

    # ---- RAG interest resolver (interests whose words are NOT in the dataset) ----
    rag_enabled: bool = True
    rag_top_papers: int = 12                 # papers retrieved as grounding context
    rag_expansion_terms: int = 8             # dataset terms added to an out-of-vocabulary query
    rag_min_char_sim: float = 0.12           # mean top-5 character n-gram cosine for coverage "related"
    rag_none_floor: float = 0.08             # below this nothing in the dataset resembles the text
    rag_use_llm: bool = True                 # if a chat model is enabled, also use it to rewrite/ground the query
    rag_dense_model: Optional[str] = None    # optional sentence-embedding retriever, e.g. "sentence-transformers/all-MiniLM-L6-v2"

    # ---- LLM layer (LangChain chat model) ----
    # Any `init_chat_model` string works, e.g. "anthropic:claude-sonnet-5-5", "openai:gpt-4o".
    use_llm_explanations: bool = False
    llm_model: str = "anthropic:claude-sonnet-5-5"
    llm_temperature: Optional[float] = None  # None = provider default (some models reject custom values)
    llm_max_tokens: int = 600
    llm_concurrency: int = 5

    def to_dict(self):
        return asdict(self)

    def cache_dict(self):
        """Settings that change the *built* pipeline (LLM settings do not)."""
        d = asdict(self)
        for k in ("use_llm_explanations", "llm_model", "llm_temperature", "llm_max_tokens",
                  "llm_concurrency", "top_k", "mmr_lambda", "weights", "rag_use_llm"):
            d.pop(k, None)
        return d
