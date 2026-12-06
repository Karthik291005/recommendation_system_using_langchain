"""NLP Agent: semantic representations and topics from title/abstract/keywords.

LangChain pieces used here
  PaperDocumentLoader   cleaned papers  -> Documents
  Embeddings            TfidfLsaEmbeddings (offline default) or HuggingFaceEmbeddings (SPECTER...)
  NumpyVectorStore      paper store  (retrieval for pseudo-relevance feedback / evidence)
                        author store (retrieval of semantically close researchers)

Outputs (added to the pipeline state)
  paper_emb     (P x d)  l2-normalised paper embeddings
  author_emb    (A x d)  weighted mean of the author's paper embeddings
  paper_topics  (P x K)  NMF topic distribution per paper (rows sum to 1)
  author_topics (A x K)  weighted mean of the author's paper topics
  topic_labels  list[str] top terms per topic
  author_terms  per-author top TF-IDF terms (used for keyword overlap + explanations)
  embedder, paper_store, author_store
"""
import numpy as np
import scipy.sparse as sp
from langchain_core.documents import Document
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .base import AgentRunnable, dedupe_terms, l1_normalize, l2_normalize
from .embeddings import TfidfLsaEmbeddings, make_hf_embeddings
from .loaders import AuthorDocumentLoader, PaperDocumentLoader
from .textnorm import normalize_interest
from .vectorstore import NumpyVectorStore

EXTRA_STOP = {
    "abstract", "paper", "propose", "proposed", "approach", "results", "result",
    "show", "shown", "based", "using", "study", "method", "methods", "novel",
    "present", "presents", "work", "also", "used", "use", "new", "however",
    "different", "various", "important", "existing", "recent", "problem",
    "problems", "analysis", "review", "survey", "research", "provide", "provides",
    "discuss", "including", "e.g", "et", "al", "can", "may", "one", "two", "first",
    "system", "systems", "model", "models", "data", "performance", "algorithm",
    "algorithms", "technique", "techniques", "applications", "application",
    "development", "challenges", "future", "state", "art", "overview",
}
STOP = sorted(set(ENGLISH_STOP_WORDS) | EXTRA_STOP)


class NLPAgent(AgentRunnable):
    name = "NLPAgent"

    def run(self, state: dict) -> dict:
        papers, W = state["papers"], state["W"]

        # 1. papers -> LangChain Documents
        loader = PaperDocumentLoader(papers)
        docs = list(loader.lazy_load())
        texts = [d.page_content for d in docs]

        # 2. TF-IDF (used for topics, keyword terms and the offline embeddings)
        n = len(texts)
        vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min(3, max(1, n // 500)), max_df=0.4,
            stop_words=STOP, sublinear_tf=True, max_features=60000,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b", dtype=np.float32)
        X = vec.fit_transform(texts)
        self.vec = vec                      # kept so unseen text can be projected later (cold start)
        vocab = np.array(vec.get_feature_names_out())
        self.log.info("TF-IDF matrix %s", X.shape)

        # 3. LangChain Embeddings -> paper embeddings
        self.embedder, paper_emb = self._embed(texts, X)
        paper_topics, topic_labels = self._topics(X, vocab)

        # 4. paper-level -> author-level
        author_emb = l2_normalize(W @ paper_emb)
        author_topics = l1_normalize(W @ paper_topics)
        author_terms = self._author_terms(W @ X, vocab)

        # 5. vector stores (LangChain VectorStore interface)
        paper_store = NumpyVectorStore.from_embeddings(self.embedder, paper_emb, docs)
        author_store = NumpyVectorStore.from_embeddings(
            self.embedder, author_emb, list(AuthorDocumentLoader(state["profiles"]).lazy_load()))

        return {
            "tfidf": X, "vocab": vocab, "paper_emb": paper_emb, "author_emb": author_emb,
            "paper_topics": paper_topics, "author_topics": author_topics,
            "topic_labels": topic_labels, "author_terms": author_terms,
            "embedder": self.embedder, "paper_store": paper_store, "author_store": author_store,
        }

    # ---------- embeddings ----------
    def _embed(self, texts, X):
        if self.cfg.embedding_backend == "huggingface":
            emb = make_hf_embeddings(self.cfg.hf_model)
            vecs = np.asarray(emb.embed_documents([t[:2000] for t in texts]), dtype=float)
            return emb, l2_normalize(vecs)
        emb = TfidfLsaEmbeddings(self.vec, self.cfg.lsa_dims, self.cfg.random_state).fit(X)
        return emb, emb.transform_matrix(X)

    # ---------- topic model ----------
    def _topics(self, X, vocab):
        k = min(self.cfg.n_topics, max(2, X.shape[0] // 20))
        nmf = NMF(n_components=k, init="nndsvda", random_state=self.cfg.random_state,
                  max_iter=250, tol=1e-3)
        Wt = nmf.fit_transform(X)
        self.nmf = nmf
        Wt = Wt + 1e-9
        labels = []
        for comp in nmf.components_:
            top = vocab[np.argsort(-comp)[:12]]
            labels.append(", ".join(dedupe_terms(top)[:5]))
        return l1_normalize(Wt), labels

    # ---------- per-author top terms ----------
    def _author_terms(self, A, vocab):
        A = sp.csr_matrix(A)
        N = self.cfg.top_terms_per_author
        out = []
        for i in range(A.shape[0]):
            s, e = A.indptr[i], A.indptr[i + 1]
            idx, val = A.indices[s:e], A.data[s:e]
            if len(val) > N:
                sel = np.argpartition(-val, N)[:N]
                idx, val = idx[sel], val[sel]
            order = np.argsort(-val)
            out.append((idx[order], val[order]))
        return out

    # ---------- project NEW text into the existing spaces (cold start) ----------
    def transform_text(self, text: str):
        """Return (emb (d,), topics (K,), tfidf_row) for a text the model has never seen."""
        t = normalize_interest(text)
        X = self.vec.transform([t])
        if self.cfg.embedding_backend == "huggingface":
            emb = l2_normalize(np.asarray(self.embedder.embed_query(t[:2000]), dtype=float))
        else:
            emb = np.asarray(self.embedder.embed_query(t), dtype=float)
        topics = l1_normalize(self.nmf.transform(X) + 1e-9)
        return emb, topics[0], X
