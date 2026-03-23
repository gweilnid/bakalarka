import os
os.environ.setdefault("TAVILY_API_KEY", "placeholder")

from src.single_agent.agent import create_single_agent


def test_single_agent_created():
    agent = create_single_agent()
    assert agent is not None
