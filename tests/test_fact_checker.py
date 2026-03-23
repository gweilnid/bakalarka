from unittest.mock import patch, MagicMock
from src.multi_agent.nodes.fact_checker import fact_checker_node
from src.multi_agent.state import ResearchState
from src.models import ResearchResult, Source


def test_fact_checker_produces_verified_results():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='[{"question": "What is MCP?", "answer": "A protocol for tools", "sources": [{"url": "https://example.com", "title": "MCP", "snippet": "MCP is a protocol"}], "confidence": 0.95, "contradictions": []}]'
    )
    state = ResearchState(
        topic="MCP", questions=["What is MCP?"],
        raw_results=[ResearchResult(question="What is MCP?", answer="A protocol for tools", sources=[Source(url="https://example.com", title="MCP", snippet="MCP is a protocol")])],
        verified_results=[], analysis="", critic_verdict=None, retry_count=0, max_retries=2, final_report="", sources=[],
    )
    with patch("src.multi_agent.nodes.fact_checker.get_node_llm", return_value=mock_llm):
        result = fact_checker_node(state)
        assert len(result["verified_results"]) == 1
        assert result["verified_results"][0].confidence == 0.95
