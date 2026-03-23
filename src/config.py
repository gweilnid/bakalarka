from enum import Enum
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama


class LLMProvider(str, Enum):
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OLLAMA = "ollama"


DEFAULT_MODELS = {
    LLMProvider.ANTHROPIC: "claude-sonnet-4-20250514",
    LLMProvider.GOOGLE: "gemini-2.5-flash",
    LLMProvider.OLLAMA: "llama3",
}

# Per-node LLM provider configuration
NODE_PROVIDERS: dict[str, LLMProvider] = {
    "coordinator": LLMProvider.ANTHROPIC,
    "fact_checker": LLMProvider.ANTHROPIC,
    "analyzer": LLMProvider.ANTHROPIC,
    "critic": LLMProvider.ANTHROPIC,
    "writer": LLMProvider.ANTHROPIC,
}


def get_llm(provider: LLMProvider, model: str | None = None, temperature: float = 0.0):
    model_name = model or DEFAULT_MODELS[provider]

    match provider:
        case LLMProvider.ANTHROPIC:
            return ChatAnthropic(model=model_name, temperature=temperature)
        case LLMProvider.GOOGLE:
            return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
        case LLMProvider.OLLAMA:
            return ChatOllama(model=model_name, temperature=temperature)


def get_node_llm(node_name: str, **kwargs):
    """Get the configured LLM for a specific node."""
    provider = NODE_PROVIDERS.get(node_name, LLMProvider.ANTHROPIC)
    return get_llm(provider, **kwargs)
