"""Run the local judge against a separate, synthetic calibration set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.judge.calibration import (
    SCORE_BANDS,
    evaluate_calibration,
    load_calibration_cases,
)
from benchmark.judge.judge import AnswerJudge
from benchmark.judge.llm_client import LLMClient, get_judge_config

DEFAULT_CASES = PROJECT_ROOT / "tests" / "fixtures" / "judge_calibration.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
        help="JSON calibration cases (default: synthetic held-out fixture)",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    config = get_judge_config()
    if not config.base_url.strip():
        parser.error("judge endpoint is missing; configure BENCHMARK_JUDGE_BASE_URL")
    if not config.model.strip():
        parser.error("judge model is missing; configure BENCHMARK_JUDGE_MODEL")
    print(f"Judge model: {config.model}")

    cases = load_calibration_cases(args.cases)
    client = LLMClient(config)
    judge = AnswerJudge(client)
    scores: dict[str, int] = {}
    try:
        for case in cases:
            result = judge.judge_with_llm(
                case.question,
                case.expected_answer,
                case.generated_answer,
            )
            scores[case.case_id] = result.raw_score
    finally:
        client.close()

    report = evaluate_calibration(cases, scores)
    for case in cases:
        low, high = SCORE_BANDS[case.category]
        score = scores[case.case_id]
        status = "PASS" if low <= score <= high else "FAIL"
        print(f"{case.category:10} {case.case_id}: {score}/5 {status}")

    for category, category_scores in report.scores_by_category.items():
        if category_scores:
            print(f"{category}: {len(category_scores)} cases, scores={list(category_scores)}")
    print(f"Calibration: {'PASS' if report.passed else 'FAIL'}")
    if report.failed_case_ids:
        print("Out-of-band cases: " + ", ".join(report.failed_case_ids))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
