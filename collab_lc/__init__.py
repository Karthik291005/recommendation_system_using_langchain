"""Multi-agent research-collaboration recommender built on LangChain."""
import os

# TensorFlow is not used here; if it happens to be installed, keep its start-up notices quiet.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .config import Config          # noqa: E402
from .pipeline import CollabPipeline  # noqa: E402

__all__ = ["Config", "CollabPipeline"]
