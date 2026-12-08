"""Tests for leakage index reuse and invalidation."""

from benchmark.evaluation.leakage_checker import LeakageChecker


def test_check_rebuilds_index_when_content_changes_for_same_memory_ids() -> None:
    checker = LeakageChecker(min_overlap_chars=10)
    old_corpus = {"memory-1": "the secret phrase is alpha"}
    checker.build_index(old_corpus)

    report = checker.check(
        ["the secret phrase is alpha"],
        {"memory-1": "unrelated replacement content"},
    )

    assert report.leaked_count == 0
