"""
A2A server that wraps the Google ADK Researcher agent.
Run standalone: python -m src.a2a.server
Listens on http://localhost:8001
"""
import asyncio
import json
import uuid
from aiohttp import web
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from src.researcher.agent import create_researcher_agent


class A2AServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8001):
        self.host = host
        self.port = port
        self.agent = create_researcher_agent()
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            agent=self.agent,
            app_name="researcher_a2a",
            session_service=self.session_service,
        )

    async def handle_request(self, request: web.Request) -> web.Response:
        body = await request.json()
        method = body.get("method")

        if method == "tasks/send":
            return await self._handle_task_send(body)
        elif method == "agent/card":
            return self._handle_agent_card(body)
        else:
            return web.json_response(
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32601, "message": "Method not found"}},
                status=400,
            )

    async def _handle_task_send(self, body: dict) -> web.Response:
        params = body["params"]
        question = params["message"]["parts"][0]["text"]
        task_id = params.get("id", str(uuid.uuid4()))

        session = await self.session_service.create_session(
            app_name="researcher_a2a", user_id="a2a_caller"
        )

        from google.genai import types

        user_content = types.Content(
            role="user", parts=[types.Part.from_text(question)]
        )

        response_text = ""
        async for event in self.runner.run_async(
            user_id="a2a_caller",
            session_id=session.id,
            new_message=user_content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                response_text = event.content.parts[0].text

        result = {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": {
                "id": task_id,
                "status": {"state": "completed"},
                "artifacts": [
                    {"parts": [{"type": "text", "text": response_text}]}
                ],
            },
        }
        return web.json_response(result)

    def _handle_agent_card(self, body: dict) -> web.Response:
        card = {
            "name": "researcher",
            "description": "Research agent with Google Search capability",
            "capabilities": ["google_search"],
            "protocol": "a2a",
            "version": "0.2",
        }
        return web.json_response(
            {"jsonrpc": "2.0", "id": body.get("id"), "result": card}
        )

    def run(self):
        app = web.Application()
        app.router.add_post("/", self.handle_request)
        web.run_app(app, host=self.host, port=self.port)


if __name__ == "__main__":
    server = A2AServer()
    server.run()
