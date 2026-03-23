from typing import Annotated
from typing_extensions import TypedDict
import operator
from src.models import ResearchResult, VerifiedResult, Source, CriticVerdict


class ResearchState(TypedDict):
    topic: str
    questions: list[str]
    raw_results: Annotated[list[ResearchResult], operator.add]
    verified_results: list[VerifiedResult]
    analysis: str
    critic_verdict: CriticVerdict | None
    retry_count: int
    max_retries: int
    final_report: str
    sources: list[Source]


def default_state(topic: str) -> ResearchState:
    return ResearchState(
        topic=topic,
        questions=[],
        raw_results=[],
        verified_results=[],
        analysis="",
        critic_verdict=None,
        retry_count=0,
        max_retries=2,
        final_report="",
        sources=[],
    )
