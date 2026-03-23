import pytest
from unittest.mock import patch, AsyncMock
from src.multi_agent.nodes.research import research_node
from src.models import ResearchResult


@pytest.mark.asyncio
async def test_research_node_calls_a2a():
    mock_result = ResearchResult(question="Q", answer="A", sources=[])
    with patch("src.multi_agent.nodes.research.A2AClient") as MockClient:
        MockClient.return_value.research = AsyncMock(return_value=mock_result)
        result = await research_node({"question": "Q"})
        assert len(result["raw_results"]) == 1
        assert result["raw_results"][0].answer == "A"
