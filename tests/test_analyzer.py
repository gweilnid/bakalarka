from unittest.mock import patch, MagicMock
from src.multi_agent.nodes.analyzer import analyzer_node
from src.multi_agent.state import ResearchState
from src.models import VerifiedResult, Source


def test_analyzer_produces_analysis():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="## Key Findings\n\nMCP is a protocol for connecting LLMs to tools.")
    state = ResearchState(
        topic="MCP protocol", questions=["What is MCP?"], raw_results=[],
        verified_results=[VerifiedResult(question="What is MCP?", answer="A protocol", sources=[Source(url="https://example.com", title="MCP", snippet="...")], confidence=0.9, contradictions=[])],
        analysis="", critic_verdict=None, retry_count=0, max_retries=2, final_report="", sources=[],
    )
    with patch("src.multi_agent.nodes.analyzer.get_node_llm", return_value=mock_llm):
        result = analyzer_node(state)
        assert "Key Findings" in result["analysis"]
