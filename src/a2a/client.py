import json
import os
import uuid
import httpx
from src.models import ResearchResult, Source

try:
    if os.environ.get("LANGFUSE_SECRET_KEY"):
        from langfuse import Langfuse
        _LANGFUSE_AVAILABLE = True
    else:
        _LANGFUSE_AVAILABLE = False
except ImportError:
    _LANGFUSE_AVAILABLE = False


class A2AClient:
    MAX_RETRIES = 3
    BACKOFF_BASE = 2.0

    def __init__(self, base_url: str = "http://localhost:8001"):
        self.base_url = base_url

    async def _send_request(self, payload: dict) -> dict:
        import asyncio
        for attempt in range(self.MAX_RETRIES):
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(self.base_url, json=payload)
                    response.raise_for_status()
                    return response.json()
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                if attempt == self.MAX_RETRIES - 1:
                    raise
                wait = self.BACKOFF_BASE ** attempt
                await asyncio.sleep(wait)

    async def research(self, question: str) -> ResearchResult:
        span = None
        if _LANGFUSE_AVAILABLE:
            try:
                langfuse = Langfuse()
                span = langfuse.span(name="a2a_researcher_call", input={"question": question})
            except Exception:
                span = None

        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/send",
            "params": {
                "id": str(uuid.uuid4()),
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": question}],
                },
            },
        }

        try:
            response = await self._send_request(payload)
            result = response["result"]
            artifact_text = result["artifacts"][0]["parts"][0]["text"]
            data = json.loads(artifact_text)

            research_result = ResearchResult(
                question=question,
                answer=data["answer"],
                sources=[Source(**s) for s in data.get("sources", [])],
            )

            if span is not None:
                try:
                    span.end(output={"answer": research_result.answer, "source_count": len(research_result.sources)})
                except Exception:
                    pass

            return research_result
        except Exception as e:
            if span is not None:
                try:
                    span.end(status_message=str(e), level="ERROR")
                except Exception:
                    pass
            raise
