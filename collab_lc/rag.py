"""RAG interest resolver: understand ANY research-interest text, even if its words are not in the dataset.

Problem it solves
-----------------
The TF-IDF/LSA space only knows the words of the dataset. A query such as "recomender sytems",
"NLP", "quantum computing" or "LLMs" contains zero known words, so the old cold-start path
had nothing to project and stopped with "None of the words ... exist in the dataset vocabulary".

Retrieval-Augmented Generation (RAG) fixes this by *grounding the query in the corpus*:

    RETRIEVE   hybrid retrieval over the paper corpus (reciprocal-rank fusion of)
                 1. dense   : the pipeline's own embeddings (LSA / SPECTER / any LangChain Embeddings)
                 2. lexical : character n-gram TF-IDF  -> robust to typos, plurals, hyphens, partial words
                 3. semantic: optional sentence-embedding model (Config.rag_dense_model)
               + alias / stemming / fuzzy matching of single words ("nlp" -> natural language processing)
    AUGMENT    the retrieved papers supply real dataset terminology: their keywords, topics, and a
               pseudo-relevance-feedback centroid. With a chat model the query is first REWRITTEN
               (HyDE: related terms + a hypothetical paper title) so topics that are absent
               from the dataset are mapped to the closest areas that exist.
    GENERATE   (optional chat model, LCEL: prompt | llm | parser) turns the retrieved context into a
               dataset-grounded interest statement; every term it proposes is validated against the
               dataset vocabulary so it cannot invent terms. Without a chat model an extractive
               version (most frequent keywords of the retrieved papers) is used.

Nothing in the ranking itself is generated: the LLM only helps to *understand the query*. The result
always says how well the interest was matched (`coverage`) and never ends in a dead end.

coverage
    direct     every word was found in the dataset            (the original code path, unchanged)
    corrected  typos / acronyms / word forms were repaired
    related    the topic is not literally in the dataset, but related papers were retrieved
    closest    nothing close exists; the nearest research areas are used and the user is told so
    none       the text cannot be related to any paper (e.g. gibberish): empty result + guidance
"""
import difflib
import json
import logging
import re
from typing import Dict, List, Optional

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import l2_normalize
from .nlp_agent import STOP
from .textnorm import normalize_interest

log = logging.getLogger("RAG")

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]{1,}")
STOP_SET = set(STOP)

# Acronyms / informal names -> the words used in papers. Expanded additively (the acronym stays).
ALIASES: Dict[str, str] = {
    "ml": "machine learning", "dl": "deep learning", "ai": "artificial intelligence",
    "nlp": "natural language processing", "cv": "computer vision", "hci": "human computer interaction",
    "iot": "internet of things", "rl": "reinforcement learning", "gnn": "graph neural networks",
    "gnns": "graph neural networks", "cnn": "convolutional neural networks",
    "cnns": "convolutional neural networks", "rnn": "recurrent neural networks",
    "lstm": "long short term memory recurrent neural networks", "gan": "generative adversarial networks",
    "gans": "generative adversarial networks", "llm": "large language models",
    "llms": "large language models", "nn": "neural networks", "ir": "information retrieval",
    "se": "software engineering", "sdn": "software defined networking", "vr": "virtual reality",
    "ar": "augmented reality", "xr": "virtual reality augmented reality", "fl": "federated learning",
    "kg": "knowledge graph", "ocr": "optical character recognition", "asr": "automatic speech recognition",
    "uav": "unmanned aerial vehicles drones", "uavs": "unmanned aerial vehicles drones",
    "wsn": "wireless sensor networks", "cps": "cyber physical systems", "ids": "intrusion detection",
    "ddos": "denial of service attack", "pqc": "post quantum cryptography",
    "zkp": "zero knowledge proofs", "dbms": "database management", "rdbms": "relational database",
    "nosql": "non relational database", "devops": "software engineering continuous integration",
    "mlops": "machine learning deployment software engineering", "cicd": "continuous integration",
    "p2p": "peer to peer networks", "mec": "mobile edge computing", "5g": "wireless networks mobile",
    "6g": "wireless networks mobile", "nfc": "near field communication wireless", "rfid": "radio frequency identification",
    "gpu": "parallel computing graphics processing", "hpc": "high performance computing parallel",
    "qml": "quantum machine learning", "bci": "brain computer interface", "ehr": "electronic health records",
    "gis": "geographic information systems", "slam": "simultaneous localization and mapping robotics",
    "ros": "robot operating system robotics", "crypto": "cryptography", "pki": "public key infrastructure cryptography",
    "bert": "transformer language model", "gpt": "transformer language model generative",
    "chatgpt": "large language models conversational", "rag": "retrieval augmented generation language models",
}

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You help match a researcher's interests to a bibliographic corpus of computer-science papers. "
     "The corpus may not contain the exact words the researcher used, so you translate the interest "
     "into the vocabulary papers in this corpus would use. Reply with EXACTLY two lines:\n"
     "TERMS: up to 8 related research terms or phrases (synonyms, parent fields, typical methods or "
     "applications), separated by semicolons\n"
     "TITLE: one short, plausible computer-science paper title in this area\n"
     "If the text is not a research interest, reply 'TERMS:' with nothing after it."),
    ("human", "Research interest: {interests}"),
])

GROUND_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You map a researcher's stated interest to what a paper corpus actually contains. "
     "You are given retrieved context: titles and keywords of the most related papers and the main "
     "topics of the corpus. Use ONLY terminology that appears in that context; never add terms from "
     "your own knowledge. Reply with a single JSON object and nothing else:\n"
     '{{"statement": "<2 sentence research-interest statement using only context terminology>", '
     '"terms": ["<up to 8 terms copied from the context>"], '
     '"verdict": "direct" | "related" | "none", '
     '"note": "<one sentence telling the user how their interest relates to the corpus>"}}\n'
     'verdict = "direct" if the corpus covers the interest, "related" if only neighbouring areas '
     'exist, "none" if the context is unrelated.'),
    ("human", "Stated interest: {interests}\n\nRetrieved papers:\n{context}\n\nCorpus topics: {topics}"),
])


def _tokens(text: str) -> List[str]:
    return [t.lower().strip("-") for t in TOKEN_RE.findall(text or "")]


def _parse_rewrite(s: str):
    terms, title = [], ""
    for line in str(s).splitlines():
        l = line.strip()
        if l.upper().startswith("TERMS:"):
            terms = [t.strip().lower() for t in re.split(r"[;,]", l[6:]) if t.strip()][:8]
        elif l.upper().startswith("TITLE:"):
            title = l[6:].strip()
    return terms, title


def _parse_json(s: str) -> dict:
    m = re.search(r"\{.*\}", str(s), flags=re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


class InterestRAG:
    """Fit once (inside the pipeline), then `resolve(text, llm=None)` for any query."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._hf = None

    # ------------------------------------------------------------------ index
    def fit(self, papers, vocab, nlp, paper_store, paper_topics, topic_labels):
        """Build the lexical index and the vocabulary helpers. Everything is NumPy/sklearn, no network."""
        self.nlp, self.paper_store = nlp, paper_store
        self.PT, self.topic_labels = paper_topics, list(topic_labels)
        self.titles = papers["title"].tolist()
        self.years = papers["year"].astype(int).tolist()
        self.venues = papers["venue"].tolist()
        self.kw_lists = [
            [k.strip().lower() for k in re.split(r"[;,]", f"{kw};{tp}") if k.strip()]
            for kw, tp in zip(papers["keywords"].fillna(""), papers["topics"].fillna(""))]
        cards = (papers["title"] + ". " + papers["title"] + ". " + papers["keywords"].str.replace(";", " ")
                 + " " + papers["topics"].str.replace(";", " ") + " "
                 + papers["abstract"].str.slice(0, 400)).str.lower().tolist()
        self.cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                    max_features=250000, dtype=np.float32)
        self.C = self.cvec.fit_transform(cards)

        self.vocab = vocab
        self.uni = {str(t) for t in vocab if " " not in t}
        # words that are in the corpus but were dropped from the TF-IDF vocabulary because they are in
        # (almost) every paper ("computer", "human"...): harmless, never treated as unknown
        from collections import Counter
        df = Counter()
        full = (papers["title"] + " " + papers["abstract"].fillna("") + " " + papers["keywords"].fillna("")
                + " " + papers["topics"].fillna("")).str.lower()
        for t in full:
            df.update(set(w for w in _tokens(t) if len(w) >= 3))
        self.common = {w for w, c in df.items() if c >= 0.4 * len(papers) and w not in self.uni}
        self._by_first: Dict[str, List[str]] = {}
        for t in self.uni | {w for w in STOP_SET if len(w) >= 5}:       # stop words too: "sytems" -> "systems"
            self._by_first.setdefault(t[0], []).append(t)
        self.vocab_phrases = {str(t) for t in vocab}

        self.hf_matrix = None
        if getattr(self.cfg, "rag_dense_model", None):
            emb = self._hf_model()
            vecs = np.asarray(emb.embed_documents([c[:1500] for c in cards]), dtype=float)
            self.hf_matrix = l2_normalize(vecs)
        return self

    def _hf_model(self):
        if self._hf is None:
            from .embeddings import make_hf_embeddings
            self._hf = make_hf_embeddings(self.cfg.rag_dense_model)
        return self._hf

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_hf"] = None                                # models are re-created lazily, never pickled
        return d

    # ------------------------------------------------------------------ word-level repair
    def _stem_variants(self, t: str):
        out = [t[:-1], t[:-2], t[:-3], t + "s", t + "es", t + "ing", t + "ed"]
        if t.endswith("ies"):
            out.append(t[:-3] + "y")
        if t.endswith("y"):
            out.append(t[:-1] + "ies")
        return [v for v in out if len(v) >= 4]

    def _repair(self, tok: str) -> Optional[str]:
        """alias is handled by the caller; here: word form, hyphen, then fuzzy spelling."""
        for v in self._stem_variants(tok):
            if v in self.uni:
                return v
        if "-" in tok and tok.replace("-", "") in self.uni:
            return tok.replace("-", "")
        if len(tok) >= 5:
            near = [c for c in self._by_first.get(tok[0], []) if abs(len(c) - len(tok)) <= 2]
            m = difflib.get_close_matches(tok, near, n=1, cutoff=0.82)
            if m:
                return m[0]
        return None

    def analyse_words(self, text: str):
        """Split the content words into: found / alias-expanded / repaired / unresolved."""
        found, alias_map, fixed, unresolved = [], {}, {}, []
        for t in _tokens(text):
            if t in ALIASES:
                alias_map[t] = ALIASES[t]
                if t in self.uni:
                    found.append(t)
                continue
            if t in STOP_SET or t in self.common or len(t) < 3:
                continue
            if t in self.uni:
                found.append(t)
                continue
            parts = [p for p in t.split("-") if len(p) >= 3]
            if len(parts) > 1 and all(p in self.uni or p in STOP_SET for p in parts):
                found.append(t)
                continue
            r = self._repair(t)
            if r in STOP_SET:                         # a misspelt stop word: nothing to look up
                continue
            if r:
                fixed[t] = r
            else:
                unresolved.append(t)
        return found, alias_map, fixed, unresolved

    # ------------------------------------------------------------------ retrieval
    def _rank_lists(self, text: str, n: int):
        text = normalize_interest(text)
        lists, sims = {}, {}
        emb, _, X = self.nlp.transform_text(text)
        if X.nnz > 0 and np.linalg.norm(emb) > 0:
            idx, sc = self.paper_store.search_indices(emb, n * 3)
            lists["dense"] = list(idx)
            sims["dense"] = dict(zip(idx.tolist(), sc.tolist()))
        q = self.cvec.transform([text])
        if q.nnz:
            s = np.asarray((self.C @ q.T).todense()).ravel()
            top = np.argpartition(-s, min(n * 3, len(s) - 1))[: n * 3]
            top = top[np.argsort(-s[top])]
            top = top[s[top] > 0]
            lists["char"] = list(top)
            sims["char"] = {int(i): float(s[i]) for i in top}
        if self.hf_matrix is not None:
            v = l2_normalize(np.asarray(self._hf_model().embed_query(text[:1500]), dtype=float))
            s = self.hf_matrix @ v
            top = np.argsort(-s)[: n * 3]
            lists["semantic"] = list(top)
            sims["semantic"] = {int(i): float(s[i]) for i in top}
        return lists, sims

    @staticmethod
    def _rrf(lists: Dict[str, list], k: int = 60) -> Dict[int, float]:
        score: Dict[int, float] = {}
        for lst in lists.values():
            for r, i in enumerate(lst):
                score[int(i)] = score.get(int(i), 0.0) + 1.0 / (k + r + 1)
        return score

    def retrieve(self, text: str, n: int = None):
        """Hybrid retrieval -> (paper indices, weights in [0,1], strength, per-retriever sims)."""
        n = n or self.cfg.rag_top_papers
        lists, sims = self._rank_lists(text, n)
        if not lists:
            return np.array([], int), np.array([]), 0.0, {}
        fused = self._rrf(lists)
        top = sorted(fused, key=fused.get, reverse=True)[:n]
        best = np.array([max(sims[name].get(i, 0.0) for name in sims) for i in top])
        char5 = float(np.mean([sims.get("char", {}).get(i, 0.0) for i in top[:5]])) if "char" in sims else 0.0
        dense5 = float(np.mean([sims.get("dense", {}).get(i, 0.0) for i in top[:5]])) if "dense" in sims else 0.0
        sem5 = float(np.mean([sims.get("semantic", {}).get(i, 0.0) for i in top[:5]])) if "semantic" in sims else 0.0
        strength = max(char5, 0.5 * dense5, 0.5 * sem5)
        return np.array(top, int), np.clip(best, 0, None), strength, sims

    # ------------------------------------------------------------------ augment
    def _expansion_terms(self, idx, w, avoid: set, n: int):
        """Most frequent keywords / OpenAlex topics of the retrieved papers (score weighted)."""
        cnt: Dict[str, float] = {}
        for i, wi in zip(idx, w):
            for k in self.kw_lists[int(i)]:
                if k and len(k) > 2:
                    cnt[k] = cnt.get(k, 0.0) + float(wi) + 1e-6
        ranked = sorted(cnt, key=cnt.get, reverse=True)
        out = []
        for k in ranked:
            if k in avoid or any(k in a or a in k for a in avoid):
                continue
            out.append(k)
            if len(out) >= n:
                break
        return out

    def _valid_terms(self, terms) -> List[str]:
        """Keep only terms whose words exist in the dataset vocabulary (no hallucinated terms)."""
        ok = []
        for t in terms:
            words = [w for w in _tokens(str(t)) if w not in STOP_SET and len(w) >= 3]
            if words and all((w in self.uni) or (self._repair(w) is not None) for w in words):
                ok.append(str(t).lower().strip())
        return ok

    def _closest_topics(self, idx, w, n=3):
        if len(idx) == 0:
            return []
        ww = (np.clip(w, 0, None) + 1e-9)
        ww = ww / ww.sum()
        mix = ww @ self.PT[idx]
        return [", ".join(self.topic_labels[t].split(", ")[:3]) for t in np.argsort(-mix)[:n]]

    # ------------------------------------------------------------------ LCEL chains
    def _call_chain(self, prompt, llm, **kw):
        chain = prompt | llm | StrOutputParser()
        return chain.invoke(kw)

    # ------------------------------------------------------------------ main entry
    def resolve(self, text: str, llm=None) -> dict:
        """Understand `text`. Never raises for an unknown topic; always returns a dict (see module doc)."""
        text = normalize_interest(text)
        found, alias_map, fixed, unresolved = self.analyse_words(text)
        # Spelling repairs are only trusted when EVERY word could be resolved. If some word is genuinely
        # unknown ("sourdough"), a repair like baking->banking would pull the query to the wrong area, so
        # the character n-gram retriever (typo tolerant by itself) handles the rest.
        possible_spelling = {}
        if unresolved and fixed:
            possible_spelling, fixed = fixed, {}
        extra = list(alias_map.values()) + list(fixed.values())
        expanded = " ".join([text] + extra)

        info = {
            "original": text, "coverage": "direct", "found_words": found, "alias_map": alias_map,
            "corrected_words": fixed, "unresolved_words": unresolved, "expansion_terms": [],
            "retrieved": [], "paper_idx": np.array([], int), "paper_w": np.array([]),
            "grounded_text": expanded, "llm_used": False, "closest_topics": [], "strength": 0.0,
            "possible_spelling": possible_spelling, "note": "",
        }
        if not unresolved and (found or fixed or alias_map):
            if fixed or alias_map:
                info["coverage"] = "corrected"
                info["note"] = self._note_corrected(alias_map, fixed)
            return info                                        # standard path: no retrieval needed

        # ---- the interest contains words the dataset has never seen -> RAG ----
        rewrite_terms, hyde_title = [], ""
        if llm is not None and self.cfg.rag_use_llm:
            try:
                out = self._call_chain(HYDE_PROMPT, llm, interests=text)
                rewrite_terms, hyde_title = _parse_rewrite(out)
                info["llm_used"] = bool(rewrite_terms or hyde_title)
            except Exception as e:                              # offline / no key / quota: carry on
                log.warning("LLM query rewrite failed (%s); using extractive RAG only.", type(e).__name__)
        q_text = " ".join([expanded] + rewrite_terms + ([hyde_title] if hyde_title else []))

        idx, w, strength, _ = self.retrieve(q_text)
        info["strength"] = round(float(strength), 4)
        if len(idx) == 0 or strength < self.cfg.rag_none_floor:
            info.update(coverage="none", closest_topics=self._closest_topics(idx, w))
            info["note"] = (f"I could not relate \"{text}\" to any research area in this dataset. "
                            f"Try specific computer-science terms. The dataset's main areas include: "
                            + "; ".join(", ".join(l.split(", ")[:2]) for l in self.topic_labels[:6]) + ".")
            return info

        avoid = set(_tokens(text)) | set(found)
        ext_terms = self._expansion_terms(idx, w, avoid, self.cfg.rag_expansion_terms)
        terms = self._valid_terms(rewrite_terms) + ext_terms
        terms = list(dict.fromkeys(terms))[: self.cfg.rag_expansion_terms]

        retrieved = [{"title": self.titles[i], "year": self.years[i], "venue": self.venues[i],
                      "score": round(float(s), 3)} for i, s in zip(idx[:5], w[:5])]
        info.update(expansion_terms=terms, paper_idx=idx, paper_w=w, retrieved=retrieved,
                    closest_topics=self._closest_topics(idx, w),
                    grounded_text=" ".join([expanded] + terms))

        verdict, llm_note = None, ""
        if llm is not None and self.cfg.rag_use_llm:
            try:
                ctx = "\n".join(f"{n + 1}. {self.titles[i]} | keywords: {', '.join(self.kw_lists[i][:6])}"
                                for n, i in enumerate(idx[:8]))
                out = _parse_json(self._call_chain(GROUND_PROMPT, llm, interests=text, context=ctx,
                                                   topics="; ".join(self.topic_labels[:10])))
                gt = self._valid_terms(out.get("terms", []))
                if gt:
                    terms = list(dict.fromkeys(gt + terms))[: self.cfg.rag_expansion_terms]
                    info["expansion_terms"] = terms
                    info["grounded_text"] = " ".join([expanded] + terms)
                verdict, llm_note = out.get("verdict"), str(out.get("note", "")).strip()
                info["llm_used"] = True
            except Exception as e:
                log.warning("LLM grounding failed (%s); using extractive RAG only.", type(e).__name__)

        literal = bool(found)                                   # part of the text was in the dataset
        if strength >= self.cfg.rag_min_char_sim or info["llm_used"] and verdict in ("direct", "related"):
            info["coverage"] = "related"
        else:
            info["coverage"] = "closest"
        info["note"] = self._note_rag(text, info, literal, llm_note, alias_map, fixed)
        return info

    # ------------------------------------------------------------------ messages
    @staticmethod
    def _note_corrected(alias_map, fixed):
        bits = [f"'{a}' read as '{b}'" for a, b in alias_map.items()]
        bits += [f"'{a}' read as '{b}'" for a, b in fixed.items()]
        return "Interpreted your text: " + "; ".join(bits) + "."

    def _note_rag(self, text, info, literal, llm_note, alias_map, fixed):
        unk = ", ".join(f"'{w}'" for w in info["unresolved_words"][:4])
        areas = "; ".join(info["closest_topics"][:3])
        terms = ", ".join(info["expansion_terms"][:5])
        pre = self._note_corrected(alias_map, fixed) + " " if (alias_map or fixed) else ""
        if info["coverage"] == "related":
            msg = (f"{pre}{unk or 'Your text'} does not appear literally in the dataset, so it was mapped to "
                   f"related work found by retrieval ({terms}). Closest areas: {areas}.")
        else:
            msg = (f"{pre}No close match for {unk or 'your text'} in this dataset (computer-science papers). "
                   f"Showing the nearest research areas ({areas}); results are best-effort, "
                   f"so try more specific terms if they look off.")
        if llm_note:
            msg += " " + llm_note
        return msg

    # ------------------------------------------------------------------ LCEL view
    def as_runnable(self, llm=None):
        """The RAG step as a LangChain Runnable:  str -> info dict  (shows up in tracing)."""
        return RunnableLambda(lambda t: self.resolve(t, llm=llm), name="interest_rag")


class RagPaperRetriever(BaseRetriever):
    """LangChain retriever over the paper corpus that understands out-of-vocabulary queries."""
    pipeline: object
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        pipe = self.pipeline
        q = pipe.agents["coldstart"].build_query(query, llm=pipe.rag_llm)
        if q.get("empty"):
            return []
        store = pipe.state["paper_store"]
        top, sc = store.search_indices(q["emb"], self.k)
        docs = []
        for i, s in zip(top, sc):
            d = store.documents[int(i)]
            docs.append(Document(page_content=d.page_content, metadata={**d.metadata, "score": float(s)}))
        return docs
