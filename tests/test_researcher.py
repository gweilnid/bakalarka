from src.researcher.agent import create_researcher_agent


def test_researcher_agent_created():
    agent = create_researcher_agent()
    assert agent.name == "researcher"
    assert len(agent.tools) > 0
