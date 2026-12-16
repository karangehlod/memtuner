"""Tests for leakage index reuse and invalidation."""

import pytest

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


def test_check_does_not_report_overlap_from_another_user() -> None:
    checker = LeakageChecker(min_overlap_chars=10)

    report = checker.check(
        ["the secret phrase belongs to user one"],
        {"memory-2": "the secret phrase belongs to user one"},
        query_user_ids=["user-1"],
        memory_user_ids={"memory-2": "user-2"},
    )

    assert report.leaked_count == 0


def test_check_keeps_same_user_and_global_overlaps() -> None:
    checker = LeakageChecker(min_overlap_chars=10)
    query = "the secret phrase belongs to user one"

    same_user_report = checker.check(
        [query],
        {"same-user-memory": query},
        query_user_ids=["user-1"],
        memory_user_ids={"same-user-memory": "user-1"},
    )
    global_report = checker.check(
        [query],
        {"global-memory": query},
        query_user_ids=["user-1"],
        memory_user_ids={"global-memory": None},
    )

    assert same_user_report.leaked_count == 1
    assert global_report.leaked_count == 1


def test_check_rebuilds_cached_index_when_memory_ownership_changes() -> None:
    checker = LeakageChecker(min_overlap_chars=10)
    query = "the secret phrase belongs to user one"
    memories = {"memory-1": query}

    first_report = checker.check(
        [query],
        memories,
        query_user_ids=["user-1"],
        memory_user_ids={"memory-1": "user-1"},
    )
    second_report = checker.check(
        [query],
        memories,
        query_user_ids=["user-1"],
        memory_user_ids={"memory-1": "user-2"},
    )

    assert first_report.leaked_count == 1
    assert second_report.leaked_count == 0


def test_check_rejects_query_ownership_count_mismatch() -> None:
    checker = LeakageChecker(min_overlap_chars=10)

    with pytest.raises(ValueError, match="query_user_ids"):
        checker.check(
            ["first query", "second query"],
            {"memory-1": "memory content"},
            query_user_ids=["user-1"],
        )
