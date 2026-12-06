"""A small exact-search `VectorStore` that accepts PRE-COMPUTED vectors.

Why a custom store: researcher vectors are *weighted means* of paper vectors, so they cannot
be produced by `embed_documents(page_content)`. This store keeps the vectors in a NumPy matrix
(rows are unit length -> dot product = cosine) and still speaks the full LangChain
`VectorStore` / `Retriever` interface:

    store.similarity_search("federated learning", k=5)
    store.as_retriever(search_kwargs={"k": 10}).invoke("graph neural networks")

The agents use the fast path `search_indices(vec, k, mask=..., exclude=...)`.
"""
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore


class NumpyVectorStore(VectorStore):
    def __init__(self, embedding: Embeddings, vectors: np.ndarray, documents: Sequence[Document]):
        assert len(vectors) == len(documents)
        self._embedding = embedding
        self.vectors = np.asarray(vectors, dtype=np.float64)
        self.documents = list(documents)

    # ---------------------------------------------------------------- construction
    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @classmethod
    def from_embeddings(cls, embedding, vectors, documents) -> "NumpyVectorStore":
        return cls(embedding, np.asarray(vectors), documents)

    @classmethod
    def from_texts(cls, texts: List[str], embedding: Embeddings,
                   metadatas: Optional[List[dict]] = None, **kwargs: Any) -> "NumpyVectorStore":
        vecs = np.asarray(embedding.embed_documents(list(texts)), dtype=np.float64)
        docs = [Document(page_content=t, metadata=(metadatas[i] if metadatas else {}))
                for i, t in enumerate(texts)]
        return cls(embedding, vecs, docs)

    def add_texts(self, texts: Iterable[str], metadatas: Optional[List[dict]] = None,
                  **kwargs: Any) -> List[str]:
        texts = list(texts)
        vecs = np.asarray(self._embedding.embed_documents(texts), dtype=np.float64)
        start = len(self.documents)
        self.vectors = np.vstack([self.vectors, vecs])
        self.documents += [Document(page_content=t, metadata=(metadatas[i] if metadatas else {}))
                           for i, t in enumerate(texts)]
        return [str(start + i) for i in range(len(texts))]

    def __len__(self):
        return len(self.documents)

    # ---------------------------------------------------------------- fast path
    def search_indices(self, vector, k: int, mask: Optional[np.ndarray] = None,
                       exclude: Sequence[int] = ()) -> Tuple[np.ndarray, np.ndarray]:
        """Top-k row indices (best first) and cosine scores. `mask` = boolean allow-list."""
        v = np.asarray(vector, dtype=np.float64)
        scores = self.vectors @ v
        scores = np.where(mask, scores, -np.inf) if mask is not None else scores.copy()
        for e in exclude:
            scores[e] = -np.inf
        n_valid = int(np.isfinite(scores).sum())
        k = min(k, n_valid)
        if k <= 0:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return top, scores[top]

    # ---------------------------------------------------------------- VectorStore API
    def similarity_search_with_score_by_vector(
            self, embedding: List[float], k: int = 4,
            filter: Optional[Callable[[Document], bool]] = None, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        mask = None
        if filter is not None:
            mask = np.array([bool(filter(d)) for d in self.documents])
        idx, sc = self.search_indices(embedding, k, mask=mask)
        return [(self.documents[i], float(s)) for i, s in zip(idx, sc)]

    def similarity_search_by_vector(self, embedding, k: int = 4, **kwargs) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score_by_vector(embedding, k, **kwargs)]

    def similarity_search_with_score(self, query: str, k: int = 4, **kwargs):
        return self.similarity_search_with_score_by_vector(self._embedding.embed_query(query), k, **kwargs)

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, **kwargs)]

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        return lambda s: float(s)                 # cosine already in [-1, 1]
