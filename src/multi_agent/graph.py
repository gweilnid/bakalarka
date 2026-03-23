from langgraph.graph import StateGraph, START, END
from src.multi_agent.state import ResearchState
from src.multi_agent.nodes.coordinator import coordinator_node, route_to_researchers
from src.multi_agent.nodes.research import research_node
from src.multi_agent.nodes.fact_checker import fact_checker_node
from src.multi_agent.nodes.analyzer import analyzer_node
from src.multi_agent.nodes.critic import critic_node, should_retry
from src.multi_agent.nodes.writer import writer_node


def build_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("coordinator", coordinator_node)
    builder.add_node("research", research_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("analyzer", analyzer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("writer", writer_node)

    builder.add_edge(START, "coordinator")
    builder.add_conditional_edges("coordinator", route_to_researchers, ["research"])
    builder.add_edge("research", "fact_checker")
    builder.add_edge("fact_checker", "analyzer")
    builder.add_edge("analyzer", "critic")
    builder.add_conditional_edges("critic", should_retry, ["coordinator", "writer"])
    builder.add_edge("writer", END)

    return builder.compile()
