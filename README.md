# Multi-Agent Research Collaboration Recommender — LangChain implementation

Same system and same numbers as the original `collab_recsys` project, rebuilt on **LangChain 1.x**:
bibliographic data → researcher profiles → NLP + network + trend analysis → collaborator
recommendations → explanations, for researchers in the dataset **and** for new researchers (cold start).

> **Verified equivalence.** On the full dataset this port returns the *identical* ranked list, scores
> (max abs. difference 0.0) and explanation text as the original for `recommend` and `recommend-new`,
> and reproduces the original temporal-split evaluation exactly (cutoff 2021: HitRate@10 / NDCG@10 =
> 0.118 / 0.035 full system, 0.130 / 0.037 with MMR, 0.173 / 0.068 learned weights).

## Quick start
```bash
pip install -r requirements.txt
# put research_collaboration_dataset.csv in data/   (or pass --data path)
python main.py build                                    # first build takes a few minutes, then cached
python main.py search --name "shen"
python main.py recommend --author "Xuemin Shen" -k 10
python main.py recommend-new --name "Jane Doe" --interests "federated learning, edge computing" -k 10
python main.py explain --author "Xuemin Shen" --other "Zhu Han"
python main.py topic --query "graph neural networks"    # semantic search over researchers + papers
python main.py recommend-new --name "Dev" --interests "kubernetes microservices"   # words NOT in the dataset -> RAG
python rag_eval.py                                      # benchmark of the RAG layer (see below)
python main.py evaluate --cutoff 2021
python main.py graph                                    # the LCEL graph as Mermaid
streamlit run app.py                                    # demo UI

# optional LLM-written explanations (any LangChain chat model; Anthropic shown)
export ANTHROPIC_API_KEY=...
python main.py recommend --author "Xuemin Shen" --llm
python main.py recommend --author "Xuemin Shen" --llm --model "openai:gpt-4o"   # needs langchain-openai
```
Quick dev loop: add `--sample 1500` to work on a random 1,500-paper subset (builds in ~20 s).
Research-domain input is case-insensitive: `artificial intelligence`, `Artificial Intelligence`, `ARTIFICIAL INTELLIGENCE`
and `aRtIfIcIaL iNtElLiGeNcE` give identical output (`collab_lc/textnorm.py`).
Tests (offline, fake chat models, no API key): `COLLAB_DATA=path/to/csv pytest -q tests`.

## RAG interest resolver: interests that are not in the dataset (new)

**Before:** typing an interest whose words the dataset does not contain (a typo, an acronym such as `NLP`, or a
topic nobody in the dataset wrote about) ended with *"None of the words in `interests` exist in the dataset
vocabulary"*. **Now** the text is *grounded in the corpus* by a retrieval-augmented pipeline (`collab_lc/rag.py`)
and the system always answers, telling you how it understood the text.

```
interests text
   |  words the dataset knows?  -> yes: original path, results IDENTICAL to before
   v  no
RETRIEVE   hybrid search over all papers, fused with reciprocal-rank fusion:
             dense  (the pipeline embeddings: LSA, or SPECTER with --backend huggingface)
             lexical (character n-gram TF-IDF: typo / plural / hyphen tolerant)
             semantic (optional sentence-embedding model: Config.rag_dense_model)
           + acronym table (NLP, LLM, IoT, GNN ...), word-form and fuzzy spelling repair
AUGMENT    related papers supply real dataset terminology (keywords, OpenAlex topics) and a pseudo-relevance
           feedback centroid; with a chat model the query is first rewritten (HyDE: related terms + a
           hypothetical paper title) so a topic absent from the dataset maps to the nearest areas that exist
GENERATE   (optional) prompt | chat model | parser turns the retrieved context into a grounded statement.
           Every term the model proposes is checked against the dataset vocabulary, so it cannot invent terms.
           Without a chat model the same step is extractive (most frequent keywords of the retrieved papers).
   v
ranking: the unchanged cold-start scoring (semantic + trend + feasibility - popularity, MMR)
```
The result carries a `rag` block (`pipe.last_cold_info["rag"]`) with a **coverage** level:

| coverage | meaning | example |
|---|---|---|
| `direct` | every word is in the dataset (original code path) | `federated learning` |
| `corrected` | acronym, spelling or word form repaired | `NLP`, `recomender sytems`, `blockchains` |
| `related` | the topic is not literally there, related papers were retrieved | `kubernetes microservices` |
| `closest` | nothing close exists; nearest areas shown, flagged best-effort | `sourdough bread baking` |
| `none` | cannot be related to anything: no results, guidance + the dataset's main areas | `zzzzqqq` |

Where it is used: `recommend-new`, the Streamlit cold-start tab (banner + "How your interest was understood"),
`topic` search, `pipe.find_researchers_by_topic`, `pipe.paper_retriever` (a LangChain `BaseRetriever`) and the new
chat tool `resolve_research_interest`. The chat model is only used when LLM mode is on (`--llm` or the sidebar
checkbox); otherwise nothing leaves your machine. Switch off with `Config(rag_enabled=False)`.

**Measured** (`python rag_eval.py`, full dataset, seed 7):

| experiment | old code | with RAG |
|---|---|---|
| A. 60 words made *truly unknown* (all papers containing them removed, then queried): returns results | 0 % (error) | 98 % |
| A. same: domain agreement@10 of the recommended researchers (random pick = 0.14) | n/a | 0.37 (corrected 0.42, related 0.39, closest 0.11) |
| B. 144 typos: returns results / top-10 overlap with the clean query | 0 % when the word is the whole query | 100 % / 0.91 |
| B. 54 acronyms (`NLP`...): returns results / overlap with the spelled-out query | 0 % | 98 % / 0.90 |

`closest` results are about as good as chance, which is why they are labelled best-effort. The chat-model rewrite
(HyDE) is covered by offline tests with fake chat models; its accuracy gain was not measured here because it needs
an API key.

## Where LangChain is used

The techniques themselves (TF-IDF/LSA, NMF, PageRank, Louvain, Jensen-Shannon, MMR…) are classical
numerical methods, not LLM calls, so they stay as they are. LangChain provides the *architecture* around
them:

| Original piece | LangChain implementation | File |
|---|---|---|
| `BaseAgent` + hand-written `Coordinator` (threads, state dict) | every agent is a `Runnable[dict, dict]`; the pipeline is one **LCEL graph** with `RunnableParallel` for independent stages, `RunnablePassthrough.assign`, `RunnableLambda`; tracing/callbacks/`.with_config` work out of the box | `base.py`, `pipeline.py` |
| CSV → papers table | `BaseLoader` subclasses yield `Document`s (papers, researchers) | `loaders.py` |
| scikit-learn TF-IDF → SVD embeddings | `Embeddings` subclass (`embed_documents` / `embed_query`); swap for `HuggingFaceEmbeddings` (SPECTER) via `--backend huggingface` | `embeddings.py` |
| `E @ q` + `argpartition` candidate search | `VectorStore` subclass (accepts pre-computed author vectors), usable as a `Retriever` | `vectorstore.py` |
| Cold-start Rocchio / pseudo-relevance feedback | the feedback papers are **retrieved from the paper vector store**, then blended into the query | `coldstart_agent.py` |
| Optional Anthropic SDK call for explanations | `facts → ChatPromptTemplate → chat model → StrOutputParser`, `.with_fallbacks([template])`, `.batch()` for concurrency; provider-agnostic via `init_chat_model` | `explainability_agent.py`, `llm.py` |

### The pipeline (one LCEL expression)
```
init | Data | temporal_cutoff | Profiling | [NLP ‖ Network] | [Trend ‖ Similarity]
     | Opportunity | Recommendation | [Explainability ‖ ColdStart]
```
```python
from collab_lc import CollabPipeline, Config
pipe = CollabPipeline(Config()).build()          # graph.invoke({}) + joblib cache
graph = pipe.build_graph()                       # a normal LangChain Runnable (LangSmith tracing works)
rec = pipe.recommend("Xuemin Shen", k=10)        # DataFrame with scores + explanation
rec = pipe.recommend_new("Jane Doe", "federated learning, edge computing")
pipe.explain_pair("Xuemin Shen", "Zhu Han")      # explain ANY pair, not only top-k
pipe.find_researchers_by_topic("blockchain")     # vector-store retrieval
pipe.paper_retriever.invoke("graph neural networks")
```

### Agents
| Agent | File | What it does |
|---|---|---|
| Data | `data_agent.py` | validates rows, drops repository records (unreliable years), merges duplicate papers (DOI/title) and duplicate researcher IDs, removes noisy OpenAlex keywords, builds the tables + quality report |
| Profiling | `profiling_agent.py` | per-researcher profile; recency- and citation-weighted author × paper matrix |
| NLP | `nlp_agent.py` | Documents → TF-IDF → `Embeddings`; NMF topics; author embeddings/topics/terms; builds the paper & author vector stores |
| Network | `network_agent.py` | co-authorship graph, PageRank, betweenness, Louvain communities, bridging, hop/Adamic-Adar features |
| Similarity | `similarity_agent.py` | embedding cosine + topic Jensen-Shannon + keyword overlap |
| Trend | `trend_agent.py` | 3-year windows, per-topic slopes, recent vs early interests, convergence |
| Opportunity | `opportunity_agent.py` | complementarity = moderate overlap × mutual expertise gap × community bridging |
| Recommendation | `recommendation_agent.py` | candidates from the author vector store + 2–3 hop neighbours, transparent weighted score, MMR |
| Explainability | `explainability_agent.py` | fact extraction + template text; optional LCEL LLM rewrite restricted to those facts |
| Cold-Start | `coldstart_agent.py` | recommendations for a researcher not in the dataset from name + interest text; unknown words are resolved by the RAG layer |
| RAG resolver | `rag.py` | hybrid retrieval + repair + grounded query expansion for interests that are not in the dataset |

All tunables are in `collab_lc/config.py`.

## Troubleshooting the LLM features
* `Could not create chat model` -> install the provider package (`python -m pip install langchain-openai` or
  `langchain-anthropic`) and set the key **in the same terminal that launches the app**
  (PowerShell: `$env:OPENAI_API_KEY="..."`, `$env:COLLAB_LLM="openai:gpt-4o"`; cmd: `set OPENAI_API_KEY=...`).
* "no API credit left" (HTTP 429 / insufficient_quota) -> add credits on the provider's billing page; API usage is
  billed separately from chat subscriptions. Everything except `--llm` works without a model.
* If `pip` is not recognised, use `python -m pip ...` and `python -m streamlit run app.py`.

## LLM safety design
The LLM never decides *who* is recommended — scoring is deterministic. It only rewrites explanations, and it
receives nothing but the structured facts JSON with an instruction not to add anything. If the model is
missing, unauthenticated or fails, the chain falls back to the deterministic template (a warning is logged
once).

Note: some current models reject non-default sampling parameters, so `temperature` is not sent unless you set
`Config.llm_temperature`.

## Data notes (from your dataset)
* 5,888 papers / 20,985 researchers; median 1 paper per researcher, only ~700 researchers with ≥ 3 papers.
* The co-authorship graph is fragmented (largest component ≈ 16% of researchers); recommendations are best
  for researchers with several papers; the pool is limited by `min_papers_pool`.
* Repository records (Zenodo, DSpace, TIB…) carry deposit dates, not publication years, so they are dropped.

## Evaluation protocol (unchanged)
Only papers ≤ cutoff are visible to every agent. Ground truth = pairs that first co-author in the next 3
years. Metrics: Precision/Recall/HitRate/MAP/NDCG@K, diversity, novelty, bootstrap 95% CIs. Baselines: random,
popularity, network-only, text-only. Ablation: drop one score component. Learned weights: logistic regression,
5-fold cross-fitted over queries.

## Known limitations (state these in the paper)
* The dataset is a sample (top-cited papers per domain/year), so a future collaboration is only visible if both
  papers are in the sample. Absolute scores are low; compare methods, not raw values.
* Candidate generation reaches only ~38–45% of future pairs (the "recall ceiling").
* On this data the hand-set weights are not optimal: removing Trend does not hurt, Complementarity adds
  nothing, and learned weights give Complementarity a negative coefficient and Popularity a positive one.
* TF-IDF/LSA is the offline default; `--backend huggingface` (allenai-specter) should improve text signals.
* Cold-start scores are ranking scores, not calibrated probabilities; the name is only a label.
* RAG can only map an unknown topic to what the dataset *does* contain. If the corpus has nothing near the topic
  (coverage `closest`) the answer is best-effort, and the interface says so.

## Layout
```
collab_langchain/
  main.py  app.py  evaluation.py  coldstart_eval.py  rag_eval.py  requirements.txt
  collab_lc/   config  base  loaders  embeddings  vectorstore  pipeline  llm  textnorm
               data_agent profiling_agent nlp_agent network_agent similarity_agent trend_agent
               opportunity_agent recommendation_agent explainability_agent coldstart_agent rag
  tests/       test_pipeline.py  fakes.py (offline fake chat models)
  data/        <- put research_collaboration_dataset.csv here
  outputs/     clean tables, profiles, network metrics, topics, recommendations, evaluation, cache
```
