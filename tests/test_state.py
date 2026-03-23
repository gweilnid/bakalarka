from src.multi_agent.state import ResearchState, default_state


def test_default_state_has_required_fields():
    state = default_state("What is MCP?")
    assert state["topic"] == "What is MCP?"
    assert state["questions"] == []
    assert state["raw_results"] == []
    assert state["verified_results"] == []
    assert state["analysis"] == ""
    assert state["critic_verdict"] is None
    assert state["retry_count"] == 0
    assert state["max_retries"] == 2
    assert state["final_report"] == ""
    assert state["sources"] == []
