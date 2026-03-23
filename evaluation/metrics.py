from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams


def create_test_case(topic: str, report: str, retrieval_context: list[str]) -> LLMTestCase:
    return LLMTestCase(input=topic, actual_output=report, retrieval_context=retrieval_context)


def get_metrics():
    faithfulness = FaithfulnessMetric(threshold=0.7)
    relevancy = AnswerRelevancyMetric(threshold=0.7)
    coherence = GEval(
        name="Coherence",
        criteria="Is the text logically structured, consistent, and well-organized?",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7,
    )
    return [faithfulness, relevancy, coherence]
