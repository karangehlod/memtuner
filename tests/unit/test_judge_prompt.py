from __future__ import annotations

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
