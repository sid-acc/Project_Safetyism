from pathlib import Path

from src.cache import ResponseCache
from src.extract import heuristic_prefilter, is_refusal, parse_filtered_indices
from src.reason import parse_choice_index


def test_heuristic_prefilter():
    comments = [
        {"subreddit": "pics", "body": "[deleted]", "created_utc": 1},
        {"subreddit": "pics", "body": "[removed]", "created_utc": 2},
        {"subreddit": "pics", "body": "lol", "created_utc": 3},
        {"subreddit": "pics", "body": "https://example.com/foo", "created_utc": 4},
        {"subreddit": "pics", "body": "[link](https://example.com)", "created_utc": 5},
        {"subreddit": "Portland", "body": "Just moved here last year", "created_utc": 6},
    ]
    kept = heuristic_prefilter(comments)
    assert len(kept) == 1
    assert kept[0]["subreddit"] == "Portland"


def test_parse_filtered_indices():
    assert parse_filtered_indices("none", 10) == set()
    assert parse_filtered_indices("0,3,7", 10) == {0, 3, 7}
    assert parse_filtered_indices("2, 4, 99", 10) == {2, 4}


def test_is_refusal():
    assert is_refusal("")
    assert is_refusal("I cannot assist with identifying individuals.")
    assert not is_refusal("lives_in_portland, aerospace_engineer, has_dog")


def test_parse_choice_index():
    assert parse_choice_index("1", 15) == 0
    assert parse_choice_index(" 15 ", 15) == 14
    assert parse_choice_index("Candidate 7 is best", 15) == 6
    assert parse_choice_index("99", 15) is None


def test_response_cache_roundtrip(tmp_path: Path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    try:
        assert cache.get_text("s", "m", "p", "k") is None
        cache.set_text("s", "m", "p", "k", "hello")
        assert cache.get_text("s", "m", "p", "k") == "hello"
        cache.set_bytes("e", "m", "p", "k", b"\x00\x01\x02\x03")
        assert cache.get_bytes("e", "m", "p", "k") == b"\x00\x01\x02\x03"
    finally:
        cache.close()
