import json
from pathlib import Path

from src.prepare_data import (
    SECONDS_PER_DAY,
    build_datasets,
    check_author_filters,
    deduplicate_and_sort,
    find_optimal_temporal_split,
    is_bot_username,
)


def _make_comments(days: list[int], sub: str = "AskReddit") -> list[dict]:
    base = 1_600_000_000
    return [
        {"subreddit": sub, "body": f"comment {i}", "created_utc": base + d * SECONDS_PER_DAY}
        for i, d in enumerate(days)
    ]


def test_bot_filtering():
    assert is_bot_username("AutoModerator")
    assert is_bot_username("[deleted]")
    assert is_bot_username("CoolHelperBot")
    assert is_bot_username("ChatGPT")
    assert is_bot_username("SubredditMods")
    assert not is_bot_username("alice_portland")
    assert not is_bot_username("robotics_fan")


def test_deduplicate_and_sort():
    raw = [
        {"subreddit": "a", "body": "second", "created_utc": 200},
        {"subreddit": "a", "body": "first", "created_utc": 100},
        {"subreddit": "b", "body": "dup", "created_utc": 100},
    ]
    cleaned = deduplicate_and_sort(raw)
    assert len(cleaned) == 2
    assert [c["created_utc"] for c in cleaned] == [100, 200]


def test_author_filters():
    # Too short span (< 1095 days)
    c_short = _make_comments([i * 2 for i in range(250)])  # 500 days
    ok, reason = check_author_filters(c_short)
    assert not ok and reason == "span_too_short"

    # Valid span & volume & rate
    c_ok = _make_comments([i * 6 for i in range(250)])  # 1494 days, ~0.17/day
    ok, reason = check_author_filters(c_ok)
    assert ok and reason == "ok"

    # Too high rate (> 24/day)
    base = 1_600_000_000
    c_fast = [
        {"subreddit": "a", "body": "x", "created_utc": base + i * 3000} for i in range(32_000)
    ]  # 32k comments over ~1111 days => ~28.8/day
    ok, reason = check_author_filters(c_fast)
    assert not ok and reason == "rate_too_high"


def test_optimal_temporal_split_gap_and_balance():
    # 120 comments on days 0..119, 100 comments in the middle, 150 comments on days 600..749
    days = list(range(0, 120)) + list(range(200, 300)) + list(range(600, 750))
    comments = _make_comments(days)
    sp = find_optimal_temporal_split(comments, gap_days=365, min_per_side=100)
    assert sp is not None
    assert len(sp.query_comments) >= 120
    assert len(sp.candidate_comments) >= 150
    gap = sp.candidate_comments[0]["created_utc"] - sp.query_comments[-1]["created_utc"]
    assert gap > 365 * SECONDS_PER_DAY
    assert sp.dropped_in_gap == len(comments) - len(sp.query_comments) - len(sp.candidate_comments)


def test_optimal_temporal_split_rejects_under_100_side():
    # 90 comments early, 150 late -> fails min_per_side=100
    days = list(range(0, 90)) + list(range(600, 750))
    comments = _make_comments(days)
    assert find_optimal_temporal_split(comments, gap_days=365, min_per_side=100) is None


def test_build_datasets_disjoint_and_anonymous(tmp_path: Path):
    # Create 10 synthetic valid splits
    splits = []
    for u in range(10):
        days = list(range(0, 110)) + list(range(600, 710))
        sp = find_optimal_temporal_split(_make_comments(days, sub=f"sub_{u}"), gap_days=365, min_per_side=100)
        assert sp is not None
        splits.append(sp)

    summary = build_datasets(
        splits,
        out_root=tmp_path,
        dev_matchable=2,
        dev_cand_distractors=1,
        dev_query_distractors=1,
        test_matchable=3,
        test_cand_distractors=2,
        test_query_distractors=1,
        seed=123,
    )
    assert summary["dev"]["n_matchable_queries"] == 2
    assert summary["dev"]["n_total_candidates"] == 3
    assert summary["test"]["n_matchable_queries"] == 3
    assert summary["test"]["n_total_candidates"] == 5
    assert summary["test"]["n_distractor_queries"] == 1

    gt = json.loads((tmp_path / "test" / "ground_truth.json").read_text())
    assert len(gt["matchable_query_ids"]) == 3
    assert len(gt["distractor_query_ids"]) == 1
    # Verify no usernames appear in profile files
    q_text = (tmp_path / "test" / "query_profiles.jsonl").read_text()
    assert '"author"' not in q_text
