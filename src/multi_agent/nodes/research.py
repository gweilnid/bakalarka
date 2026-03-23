from typing_extensions import TypedDict
from src.a2a.client import A2AClient


class ResearchWorkerState(TypedDict):
    question: str


async def research_node(state: ResearchWorkerState) -> dict:
    """Bridge node: sends question to ADK Researcher via A2A client."""
    client = A2AClient()
    result = await client.research(state["question"])
    return {"raw_results": [result]}
