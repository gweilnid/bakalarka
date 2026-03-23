from unittest.mock import patch, MagicMock
from src.multi_agent.nodes.coordinator import coordinator_node, route_to_researchers
from src.multi_agent.state import ResearchState
from src.models import CriticVerdict
from langgraph.types import Send


def test_coordinator_decomposes_topic():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='["What is MCP?", "How does MCP work?", "What are MCP use cases?"]'
    )
    state = ResearchState(
        topic="Tell me about MCP protocol", questions=[], raw_results=[],
        verified_results=[], analysis="", critic_verdict=None,
        retry_count=0, max_retries=2, final_report="", sources=[],
    )
    with patch("src.multi_agent.nodes.coordinator.get_node_llm", return_value=mock_llm):
        result = coordinator_node(state)
        assert len(result["questions"]) == 3


def test_route_to_researchers_sends_parallel():
    state = ResearchState(
        topic="MCP", questions=["Q1", "Q2", "Q3"], raw_results=[],
        verified_results=[], analysis="", critic_verdict=None,
        retry_count=0, max_retries=2, final_report="", sources=[],
    )
    sends = route_to_researchers(state)
    assert len(sends) == 3
    assert all(isinstance(s, Send) for s in sends)


def test_coordinator_increments_retry_count():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content='["New question?"]')
    state = ResearchState(
        topic="MCP", questions=["Old Q"], raw_results=[],
        verified_results=[], analysis="",
        critic_verdict=CriticVerdict(decision="retry", reason="Missing info"),
        retry_count=1, max_retries=2, final_report="", sources=[],
    )
    with patch("src.multi_agent.nodes.coordinator.get_node_llm", return_value=mock_llm):
        result = coordinator_node(state)
        assert result["retry_count"] == 2
