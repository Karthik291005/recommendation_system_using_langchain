"""LangChain `Embeddings` implementations.

`TfidfLsaEmbeddings`  offline default: TF-IDF -> truncated SVD (LSA), L2-normalised.
`make_hf_embeddings`  optional: any sentence-transformers model (e.g. allenai-specter)
                      through `langchain_huggingface.HuggingFaceEmbeddings`.

Both expose the standard `embed_documents` / `embed_query` API, so the vector stores,
retrievers and the cold-start agent do not care which one is used.
"""
import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.decomposition import TruncatedSVD

from .base import l2_normalize


class TfidfLsaEmbeddings(Embeddings):
    def __init__(self, vectorizer, dims: int = 128, random_state: int = 42):
        self.vectorizer = vectorizer
        self.dims = dims
        self.random_state = random_state
        self.svd = None

    def fit(self, X) -> "TfidfLsaEmbeddings":
        """Fit the LSA projection on the (already vectorised) corpus matrix X."""
        d = max(2, min(self.dims, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=d, random_state=self.random_state).fit(X)
        return self

    def transform_matrix(self, X) -> np.ndarray:
        return l2_normalize(self.svd.transform(X))

    def encode(self, texts) -> np.ndarray:
        return self.transform_matrix(self.vectorizer.transform([t.lower() for t in texts]))

    # ---- LangChain Embeddings API ----
    def embed_documents(self, texts):
        return self.encode(texts).tolist()

    def embed_query(self, text):
        return self.encode([text])[0].tolist()


def make_hf_embeddings(model_name: str):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as e:                                  # pragma: no cover
        raise RuntimeError("pip install langchain-huggingface sentence-transformers "
                           "to use embedding_backend='huggingface'") from e
    return HuggingFaceEmbeddings(model_name=model_name,
                                 encode_kwargs={"normalize_embeddings": True})
