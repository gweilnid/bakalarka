import json
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import get_node_llm
from src.models import CriticVerdict
from src.multi_agent.state import ResearchState

SYSTEM_PROMPT = """You are a research quality critic. Review the analysis and verified results.
Evaluate:
1. Are all aspects of the topic covered?
2. Are there significant gaps?
3. Is the analysis well-supported by the verified results?
Return JSON: {"decision": "pass" or "retry", "reason": "explanation"}
Only choose "retry" if there are significant, addressable gaps."""


def critic_node(state: ResearchState) -> dict:
    llm = get_node_llm("critic")
    verified_data = [v.model_dump() for v in state["verified_results"]]
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Topic: {state['topic']}\n\nAnalysis:\n{state['analysis']}\n\nVerified Results:\n{json.dumps(verified_data, ensure_ascii=False)}"),
    ]
    response = llm.invoke(messages)
    data = json.loads(response.content)
    return {"critic_verdict": CriticVerdict(**data)}


def should_retry(state: ResearchState) -> str:
    if state["critic_verdict"].decision == "retry" and state["retry_count"] < state["max_retries"]:
        return "coordinator"
    return "writer"
