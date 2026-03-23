import os
import chainlit as cl
from src.multi_agent.graph import build_graph
from src.multi_agent.state import default_state

try:
    if os.environ.get("LANGFUSE_SECRET_KEY"):
        from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
        _LANGFUSE_AVAILABLE = True
    else:
        _LANGFUSE_AVAILABLE = False
except ImportError:
    _LANGFUSE_AVAILABLE = False


graph = build_graph()


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(
        content="Welcome! I'm a multi-agent research assistant. Give me a topic and I'll research it for you."
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    topic = message.content
    state = default_state(topic)

    config = {}
    if _LANGFUSE_AVAILABLE:
        langfuse_handler = LangfuseCallbackHandler(
            trace_name="research-assistant",
            metadata={"topic": topic},
        )
        config = {"callbacks": [langfuse_handler]}

    status_msg = cl.Message(content="")
    await status_msg.send()

    final_report = ""
    async for event in graph.astream(state, config=config, stream_mode="updates"):
        node_name = list(event.keys())[0] if event else ""
        node_data = event.get(node_name, {})

        match node_name:
            case "coordinator":
                questions = node_data.get("questions", [])
                await status_msg.stream_token(
                    f"**Coordinator** decomposed topic into {len(questions)} questions:\n"
                    + "\n".join(f"- {q}" for q in questions) + "\n\n"
                )
            case "research":
                await status_msg.stream_token("**Researcher** (via A2A) searching...\n")
            case "fact_checker":
                verified = node_data.get("verified_results", [])
                await status_msg.stream_token(f"**Fact-Checker** verified {len(verified)} results\n\n")
            case "analyzer":
                await status_msg.stream_token("**Analyzer** synthesizing findings...\n\n")
            case "critic":
                verdict = node_data.get("critic_verdict")
                if verdict:
                    await status_msg.stream_token(f"**Critic** verdict: {verdict.decision} — {verdict.reason}\n\n")
            case "writer":
                final_report = node_data.get("final_report", "")

    if final_report:
        await cl.Message(content=final_report).send()
