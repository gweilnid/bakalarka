import os
os.environ.setdefault("TAVILY_API_KEY", "placeholder")

from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent
from src.config import get_llm, LLMProvider
from src.mcp.filesystem_server import save_report

SYSTEM_PROMPT = """You are a research assistant. Given a topic:
1. Search for relevant information using multiple queries
2. Verify facts by cross-referencing sources
3. Analyze and synthesize findings
4. Write a structured markdown report with citations
Be thorough and cite your sources."""


@tool
def save_research_report(filepath: str, content: str) -> str:
    """Save a research report as a markdown file."""
    return save_report(filepath, content)


def create_single_agent():
    llm = get_llm(LLMProvider.ANTHROPIC)
    search = TavilySearchResults(max_results=5)
    tools = [search, save_research_report]
    return create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
