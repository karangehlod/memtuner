from __future__ import annotations

from types import SimpleNamespace

from benchmark.judge.evaluator import EndToEndEvaluator
from benchmark.judge.judge import JUDGE_SYSTEM_PROMPT, AnswerJudge


class PromptCaptureClient:
    def __init__(self) -> None:
        self.system_prompt = ""

    def generate(self, prompt: str, system: str = "") -> str:
        self.system_prompt = system
        return "4"


def test_llm_judge_prompt_explicitly_accepts_semantic_equivalence() -> None:
    client = PromptCaptureClient()

    result = AnswerJudge(client).judge_with_llm(
        "Which planet does the speaker like most?",
        "Earth is the speaker's favorite planet.",
        "They like Earth the most.",
    )

    assert result.raw_score == 4
    assert "Semantically equivalent answers are correct" in client.system_prompt


def test_llm_judge_prompt_distinguishes_partial_from_wrong_answers() -> None:
    assert "A correct subset with a material omission is a 3, not a 1" in JUDGE_SYSTEM_PROMPT


def test_llm_judge_result_preserves_raw_response() -> None:
    result = AnswerJudge(PromptCaptureClient()).judge_with_llm(
        "Which planet does the speaker like most?",
        "Earth is the speaker's favorite planet.",
        "They like Earth the most.",
    )

    assert result.raw_response == "4"


def test_end_to_end_result_keeps_full_answer_for_opt_in_audit() -> None:
    generated_answer = "A" * 240

    class FixedCompletionClient:
        def __init__(self, completion: str) -> None:
            self.completion = completion
            self._config = SimpleNamespace(model="test-model")

        def generate(self, prompt: str, system: str = "") -> str:
            return self.completion

    result = EndToEndEvaluator(
        judge_method="llm_judge",
        generator_client=FixedCompletionClient(generated_answer),
        judge_client=FixedCompletionClient("4"),
    ).evaluate_query(
        query="What is the answer?",
        gold_answer="A correct answer.",
        retrieved_memory_contents=["A relevant memory."],
        retrieval_recall=1.0,
        include_audit_evidence=True,
    )

    assert result.generated_answer == generated_answer[:200]
    assert result.audit_generated_answer == generated_answer
    assert result.judge_raw_score == 4
    assert result.judge_raw_response == "4"


def test_end_to_end_result_does_not_retain_audit_evidence_by_default() -> None:
    class FixedCompletionClient:
        def __init__(self, completion: str) -> None:
            self.completion = completion
            self._config = SimpleNamespace(model="test-model")

        def generate(self, prompt: str, system: str = "") -> str:
            return self.completion

    result = EndToEndEvaluator(
        judge_method="llm_judge",
        generator_client=FixedCompletionClient("full generated response"),
        judge_client=FixedCompletionClient("4"),
    ).evaluate_query(
        query="What is the answer?",
        gold_answer="A correct answer.",
        retrieved_memory_contents=["A relevant memory."],
        retrieval_recall=1.0,
    )

    assert result.generated_answer == "full generated response"
    assert result.audit_generated_answer is None
    assert result.judge_raw_score is None
    assert result.judge_raw_response is None


def test_token_f1_audit_retains_no_verbatim_retrieved_context() -> None:
    """In token_f1 mode the "generated answer" is the retrieved corpus text itself.

    EndToEndEvaluator builds it by joining retrieved memory contents, so no audit
    field may carry it through — only the llm_judge path produces model-written
    text that is eligible for the trace.
    """
    secret_context = "VERBATIM-CORPUS-SENTINEL stored in the retrieved memory."

    result = EndToEndEvaluator(judge_method="token_f1").evaluate_query(
        query="What is the answer?",
        gold_answer="A correct answer.",
        retrieved_memory_contents=[secret_context],
        retrieval_recall=1.0,
        include_audit_evidence=True,
    )

    assert result.judge_method == "token_f1"
    assert result.audit_generated_answer is None
    assert result.judge_raw_score is None
    assert result.judge_raw_response is None
    audited = (result.audit_generated_answer, result.judge_raw_response)
    assert not any(field and "SENTINEL" in field for field in audited)
