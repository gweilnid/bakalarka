from unittest.mock import patch, MagicMock
from src.multi_agent.nodes.writer import writer_node
from src.multi_agent.state import ResearchState
from src.models import VerifiedResult, Source


def test_writer_produces_markdown_report():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="# MCP Protocol\n\n## Overview\n\nMCP is...\n\n## Sources\n\n- https://example.com")
    state = ResearchState(
        topic="MCP protocol", questions=["What is MCP?"], raw_results=[],
        verified_results=[VerifiedResult(question="What is MCP?", answer="A protocol", sources=[Source(url="https://example.com", title="MCP", snippet="...")], confidence=0.9, contradictions=[])],
        analysis="MCP is a protocol for connecting LLMs to tools.",
        critic_verdict=None, retry_count=0, max_retries=2, final_report="",
        sources=[Source(url="https://example.com", title="MCP", snippet="...")],
    )
    with patch("src.multi_agent.nodes.writer.get_node_llm", return_value=mock_llm):
        result = writer_node(state)
        assert "# MCP Protocol" in result["final_report"]
        assert "Sources" in result["final_report"]
