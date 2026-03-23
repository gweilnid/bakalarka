import json
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import Send
from src.config import get_node_llm
from src.multi_agent.state import ResearchState

SYSTEM_PROMPT = """You are a research coordinator. Given a topic, decompose it into 2-4 specific,
searchable research questions. Return ONLY a JSON array of question strings.
Example: ["What is X?", "How does X compare to Y?", "What are the main use cases of X?"]"""

RETRY_PROMPT = """The previous research was incomplete. Reason: {reason}
Original topic: {topic}
Previous questions: {previous_questions}
Generate 1-3 NEW, different research questions to fill the gaps. Return ONLY a JSON array."""


def coordinator_node(state: ResearchState) -> dict:
    llm = get_node_llm("coordinator")
    if state["critic_verdict"] and state["critic_verdict"].decision == "retry":
        prompt = RETRY_PROMPT.format(
            reason=state["critic_verdict"].reason,
            topic=state["topic"],
            previous_questions=json.dumps(state["questions"]),
        )
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        response = llm.invoke(messages)
        new_questions = json.loads(response.content)
        return {"questions": new_questions, "retry_count": state["retry_count"] + 1}
    else:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Research topic: {state['topic']}"),
        ]
        response = llm.invoke(messages)
        questions = json.loads(response.content)
        return {"questions": questions}


def route_to_researchers(state: ResearchState) -> list[Send]:
    return [Send("research", {"question": q}) for q in state["questions"]]
