import json
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import get_node_llm
from src.multi_agent.state import ResearchState

SYSTEM_PROMPT = """You are a research analyst. Given verified research results with confidence scores, synthesize the information into a coherent analysis.
Your analysis should:
1. Identify key patterns and trends
2. Note any knowledge gaps
3. Structure findings into logical sections
4. Highlight high-confidence vs low-confidence findings
Return the analysis as structured markdown text."""


def analyzer_node(state: ResearchState) -> dict:
    llm = get_node_llm("analyzer")
    verified_data = [v.model_dump() for v in state["verified_results"]]
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Topic: {state['topic']}\n\nVerified Results:\n{json.dumps(verified_data, ensure_ascii=False)}"),
    ]
    response = llm.invoke(messages)
    return {"analysis": response.content}
