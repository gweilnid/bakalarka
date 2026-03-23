import json
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import get_node_llm
from src.models import VerifiedResult, Source
from src.multi_agent.state import ResearchState

SYSTEM_PROMPT = """You are a fact-checker. Given research results, cross-reference the information and verify consistency across sources. For each result, provide:
- confidence score (0.0 to 1.0)
- list of contradictions found (empty if none)
Return a JSON array of verified results with fields: question, answer, sources (list of {url, title, snippet}), confidence, contradictions"""


def fact_checker_node(state: ResearchState) -> dict:
    llm = get_node_llm("fact_checker")
    raw_data = [r.model_dump() for r in state["raw_results"]]
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=json.dumps(raw_data, ensure_ascii=False))]
    response = llm.invoke(messages)
    verified_data = json.loads(response.content)
    verified_results = [
        VerifiedResult(question=v["question"], answer=v["answer"], sources=[Source(**s) for s in v["sources"]], confidence=v["confidence"], contradictions=v.get("contradictions", []))
        for v in verified_data
    ]
    all_sources = []
    for v in verified_results:
        all_sources.extend(v.sources)
    return {"verified_results": verified_results, "sources": all_sources}
