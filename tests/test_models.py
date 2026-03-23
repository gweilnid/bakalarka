from src.models import ResearchResult, VerifiedResult, Source, CriticVerdict


def test_research_result_creation():
    source = Source(url="https://example.com", title="Example", snippet="text")
    result = ResearchResult(question="What is MCP?", answer="A protocol", sources=[source])
    assert result.question == "What is MCP?"
    assert len(result.sources) == 1


def test_verified_result_has_confidence():
    source = Source(url="https://example.com", title="Example", snippet="text")
    result = VerifiedResult(
        question="What is MCP?",
        answer="A protocol",
        sources=[source],
        confidence=0.9,
        contradictions=[],
    )
    assert result.confidence == 0.9


def test_critic_verdict_pass():
    verdict = CriticVerdict(decision="pass", reason="Complete coverage")
    assert verdict.decision == "pass"


def test_critic_verdict_retry():
    verdict = CriticVerdict(decision="retry", reason="Missing security aspects")
    assert verdict.decision == "retry"
