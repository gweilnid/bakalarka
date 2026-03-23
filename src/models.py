from pydantic import BaseModel


class Source(BaseModel):
    url: str
    title: str
    snippet: str


class ResearchResult(BaseModel):
    question: str
    answer: str
    sources: list[Source]


class VerifiedResult(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    confidence: float
    contradictions: list[str]


class CriticVerdict(BaseModel):
    decision: str  # "pass" or "retry"
    reason: str
