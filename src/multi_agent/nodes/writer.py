import json
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import get_node_llm
from src.multi_agent.state import ResearchState

SYSTEM_PROMPT = """You are a research report writer. Given an analysis and verified sources, compose a well-structured markdown report.
The report must include:
1. A clear title based on the topic
2. An overview/introduction section
3. Main findings organized into logical sections
4. A sources section with all cited URLs
Write in clear, concise language. Cite sources inline where relevant."""


def writer_node(state: ResearchState) -> dict:
    llm = get_node_llm("writer")
    verified_data = [v.model_dump() for v in state["verified_results"]]
    sources_data = [s.model_dump() for s in state["sources"]]
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\n"
            f"Analysis:\n{state['analysis']}\n\n"
            f"Verified Results:\n{json.dumps(verified_data, ensure_ascii=False)}\n\n"
            f"Sources:\n{json.dumps(sources_data, ensure_ascii=False)}"
        )),
    ]
    response = llm.invoke(messages)
    return {"final_report": response.content}
