import pytest
from unittest.mock import AsyncMock, patch
from src.a2a.client import A2AClient
from src.models import ResearchResult


@pytest.mark.asyncio
async def test_a2a_client_send_question():
    mock_response = {
        "result": {
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "parts": [
                        {
                            "type": "text",
                            "text": '{"answer": "MCP is a protocol", "sources": [{"url": "https://example.com", "title": "MCP Docs", "snippet": "MCP is..."}]}',
                        }
                    ]
                }
            ],
        }
    }

    client = A2AClient(base_url="http://localhost:8001")
    with patch.object(client, "_send_request", new_callable=AsyncMock, return_value=mock_response):
        result = await client.research("What is MCP?")
        assert isinstance(result, ResearchResult)
        assert result.question == "What is MCP?"
        assert result.answer == "MCP is a protocol"
        assert len(result.sources) == 1
