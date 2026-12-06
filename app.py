"""Streamlit demo:  streamlit run app.py

Modes: recommendations for a researcher in the dataset, and cold start for a new researcher.
"""
import streamlit as st

from collab_lc import CollabPipeline, Config

st.set_page_config(page_title="Collaboration Recommender (LangChain)", layout="wide")


@st.cache_resource(show_spinner="Building the LangChain pipeline (first run takes a few minutes)...")
def load():
    return CollabPipeline(Config()).build()


pipe = load()
defaults = Config().weights

st.title("Multi-Agent Research Collaboration Recommender - LangChain")
st.caption("Data → Profiling → [NLP ‖ Network] → [Trend ‖ Similarity] → Opportunity → "
           "Recommendation → [Explainability ‖ Cold-start]   (one LCEL graph)")

with st.sidebar:
    mode = st.radio("Mode", ["In the dataset", "New researcher (cold start)"])
    k = st.slider("How many recommendations", 3, 20, 10)
    st.markdown("**Score weights**")
    weights = {n: st.slider(n, -0.3, 1.0, float(v), 0.05) for n, v in defaults.items()}
    use_llm = st.checkbox("LLM (explanations + understanding unknown interests)", value=False,
                          help="Uses the chat model in config / $COLLAB_LLM; falls back to the template / "
                               "extractive RAG when unavailable.")
    if use_llm != pipe.cfg.use_llm_explanations:
        pipe.use_llm(use_llm)

# ------------------------------------------------------------------ cold start
if mode.startswith("New"):
    st.subheader("Recommend collaborators for a researcher who is not in the dataset")
    new_name = st.text_input("Researcher name")
    interests = st.text_area("Research interests: domains, keywords or pasted abstracts", height=140)
    if not (new_name and interests):
        st.info("Enter a name and at least a few interest keywords.")
        st.stop()
    try:
        rec = pipe.recommend_new(new_name, interests, k=k, weights=weights)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    info = pipe.last_cold_info
    rag = info.get("rag")
    if rag and rag["coverage"] != "direct":                     # RAG: say how the text was understood
        {"corrected": st.success, "related": st.info, "closest": st.warning,
         "none": st.warning}[rag["coverage"]](rag["note"])
        with st.expander("How your interest was understood (RAG)"):
            st.write(f"**Coverage:** {rag['coverage']}" + ("  ·  chat model used" if rag["llm_used"] else ""))
            if rag["alias_map"] or rag["corrected_words"]:
                st.write("**Repaired:** " + "; ".join(f"{a} → {b}" for a, b in
                                                        {**rag["alias_map"], **rag["corrected_words"]}.items()))
            if rag["unresolved_words"]:
                st.write("**Not in the dataset:** " + ", ".join(rag["unresolved_words"]))
            if rag["expansion_terms"]:
                st.write("**Mapped to dataset terms:** " + ", ".join(rag["expansion_terms"]))
            if rag["closest_topics"]:
                st.write("**Closest research areas:** " + "; ".join(rag["closest_topics"]))
            if rag["retrieved"]:
                st.write("**Grounding papers:**")
                for p in rag["retrieved"]:
                    st.write(f"- {p['title']} ({p['year']}, {p['venue']})")
    if info["name_in_dataset"]:
        st.warning("A researcher with this name already exists in the dataset and was excluded. "
                   "Use the other mode to use their real publication history.")
    if info["inactive_signals"]:
        st.caption("Signals switched off (no publication history): " + ", ".join(info["inactive_signals"]))
    if rec.empty:
        if not rag:
            st.warning("No candidates found.")
        st.stop()
    cols = [c for c in ["semantic_sim", "trend_alignment", "feasibility"]
            if info["weights_used"].get(c, 0) != 0]
    st.dataframe(rec[["rank", "name", "affiliation", "score", "relative_weight"] + cols].round(3),
                 hide_index=True, width="stretch")
    st.bar_chart(rec.set_index("name")[[c for c in rec.columns if c.startswith("contrib_")]])
    for _, r in rec.iterrows():
        with st.expander(f"#{int(r['rank'])}  {r['name']}  (score {r['score']:.3f})"):
            st.write(r["explanation"])
    st.stop()

# ------------------------------------------------------------------ in the dataset
query = st.text_input("Search researcher by name", "")
if not query:
    st.info("Type part of a researcher's name. Researchers with several papers get the best recommendations.")
    st.stop()

matches = pipe.search_authors(query, 15)
if matches.empty:
    st.warning("No researcher found.")
    st.stop()

label = {r.author_id: f"{r.name} - {r.affiliation} ({r.n_papers} papers)" for r in matches.itertuples()}
aid = st.selectbox("Select researcher", list(label), format_func=label.get)

prof = pipe.profile(aid)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Papers", prof["n_papers"])
c2.metric("h-index (in dataset)", prof["h_index"])
c3.metric("Co-authors", prof["n_coauthors"])
c4.metric("Active", f"{prof['active_years'][0]}-{prof['active_years'][1]}")
st.write("**Top keywords:** " + ", ".join(prof["top_keywords"][:8]))
st.write("**Main venues:** " + "; ".join(prof["top_venues"]))

rec = pipe.recommend(aid, k=k, weights=weights)
if rec.empty:
    st.warning("No candidates found for this researcher.")
    st.stop()

cols = ["semantic_sim", "network_proximity", "trend_alignment", "complementarity", "feasibility"]
st.subheader("Recommended collaborators")
st.dataframe(rec[["rank", "name", "affiliation", "score"] + cols].round(3), hide_index=True, width="stretch")
st.bar_chart(rec.set_index("name")[cols])

st.subheader("Why these researchers?")
for _, r in rec.iterrows():
    with st.expander(f"#{int(r['rank'])}  {r['name']}  (score {r['score']:.3f})"):
        st.write(r["explanation"])
        st.json(pipe.last_facts[r["author_id"]], expanded=False)
