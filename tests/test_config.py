import os
from unittest.mock import patch
from src.config import get_llm, LLMProvider


def test_get_llm_anthropic():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        llm = get_llm(LLMProvider.ANTHROPIC)
        assert llm is not None


def test_get_llm_google():
    with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
        llm = get_llm(LLMProvider.GOOGLE)
        assert llm is not None


def test_get_llm_ollama():
    llm = get_llm(LLMProvider.OLLAMA, model="llama3")
    assert llm is not None


def test_get_node_llm_uses_config():
    """Test that per-node LLM config works."""
    node_config = {"coordinator": LLMProvider.GOOGLE, "writer": LLMProvider.ANTHROPIC}
    with patch.dict(os.environ, {"GOOGLE_API_KEY": "k", "ANTHROPIC_API_KEY": "k"}):
        llm = get_llm(node_config.get("coordinator", LLMProvider.ANTHROPIC))
        assert llm is not None
