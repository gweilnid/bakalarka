from unittest.mock import patch, MagicMock
from src.multi_agent.nodes.critic import critic_node, should_retry
from src.multi_agent.state import ResearchState
from src.models import CriticVerdict, VerifiedResult, Source


def test_critic_passes_good_analysis():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content='{"decision": "pass", "reason": "Comprehensive coverage"}')
    state = ResearchState(
        topic="MCP", questions=["What is MCP?"], raw_results=[],
        verified_results=[VerifiedResult(question="What is MCP?", answer="A protocol", sources=[Source(url="https://example.com", title="MCP", snippet="...")], confidence=0.9, contradictions=[])],
        analysis="Good analysis here", critic_verdict=None, retry_count=0, max_retries=2, final_report="", sources=[],
    )
    with patch("src.multi_agent.nodes.critic.get_node_llm", return_value=mock_llm):
        result = critic_node(state)
        assert result["critic_verdict"].decision == "pass"


def test_should_retry_returns_coordinator_on_retry():
    state = ResearchState(topic="MCP", questions=[], raw_results=[], verified_results=[], analysis="",
        critic_verdict=CriticVerdict(decision="retry", reason="Missing info"), retry_count=0, max_retries=2, final_report="", sources=[])
    assert should_retry(state) == "coordinator"


def test_should_retry_returns_writer_on_pass():
    state = ResearchState(topic="MCP", questions=[], raw_results=[], verified_results=[], analysis="",
        critic_verdict=CriticVerdict(decision="pass", reason="OK"), retry_count=0, max_retries=2, final_report="", sources=[])
    assert should_retry(state) == "writer"


def test_should_retry_forces_writer_on_max_retries():
    state = ResearchState(topic="MCP", questions=[], raw_results=[], verified_results=[], analysis="",
        critic_verdict=CriticVerdict(decision="retry", reason="Still missing"), retry_count=2, max_retries=2, final_report="", sources=[])
    assert should_retry(state) == "writer"
