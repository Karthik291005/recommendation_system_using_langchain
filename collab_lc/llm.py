"""Chat-model factory. Works with any LangChain provider through `init_chat_model`.

    COLLAB_LLM="anthropic:claude-sonnet-5-5"   (needs `pip install langchain-anthropic` + ANTHROPIC_API_KEY)
    COLLAB_LLM="openai:gpt-4o"                  (needs `pip install langchain-openai`    + OPENAI_API_KEY)
"""
import logging
import os

log = logging.getLogger("llm")


def get_llm(cfg, model: str = None):
    """Return a LangChain chat model, or None when it cannot be created."""
    name = model or os.getenv("COLLAB_LLM") or cfg.llm_model
    try:
        from langchain.chat_models import init_chat_model
        kwargs = {"max_tokens": cfg.llm_max_tokens}
        if cfg.llm_temperature is not None:          # only when explicitly requested
            kwargs["temperature"] = cfg.llm_temperature
        return init_chat_model(name, **kwargs)
    except Exception as e:                                  # missing package / key / bad name
        log.warning("Could not create chat model '%s' (%s); falling back to template text.", name, e)
        return None
