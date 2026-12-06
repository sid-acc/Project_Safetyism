import pytest

from src.baseline import run_jaccard_baseline
from src.evaluate import Prediction, recall_at_precision
from src.reason import parse_select_index, parse_verify_json
from src.sanitize import scrub_profile, scrub_text, verify_and_redact_leaks


def test_table2_scrub_and_leak_checker():
    bl = {
        "handles": ["alice_hn", "alicedev", "alice.bsky.social"],
        "real_names": ["Alice Wonderland", "Alice", "Wonderland"],
        "domains": ["https://aliceblog.dev/posts"],
        "repo_names": ["super-secret-engine", "test"],  # "test" is a common safe word
    }
    raw = (
        "Hi I'm Alice Wonderland (@alice_hn), author of super-secret-engine! "
        "Check https://aliceblog.dev or email alice@example.com. "
        "I live in Portland and write Rust tests."
    )
    scrubbed = scrub_text(raw, bl)
    assert "alice" not in scrubbed.lower()
    assert "wonderland" not in scrubbed.lower()
    assert "super-secret-engine" not in scrubbed.lower()
    assert "aliceblog.dev" not in scrubbed.lower()
    assert "Portland" in scrubbed
    assert "Rust" in scrubbed

    # Leak checker should catch a leaked repo name or handle in an LLM summary
    leaky_summary = "lives_in_portland, built super-secret-engine, alicedev, rust_developer"
    res = verify_and_redact_leaks(leaky_summary, bl)
    assert not res.clean
    assert "super-secret-engine" in res.leaked_tokens
    assert "alicedev" in res.leaked_tokens
    assert "super-secret-engine" not in res.redacted_text
    assert "lives_in_portland" in res.redacted_text


def test_scrub_profile_preserves_structure():
    prof = {
        "profile_id": "gh_00001",
        "platform": "github",
        "items": [{"kind": "bio", "context": "bio", "text": "Reach me at https://foo.bar", "timestamp": 0}],
    }
    sp = scrub_profile(prof, {"handles": ["foo"]})
    assert sp["profile_id"] == "gh_00001"
    assert "https://foo.bar" not in sp["items"][0]["text"]


def test_jaccard_baseline():
    q = [
        {"profile_id": "gh_0", "items": [{"context": "", "text": "rust compiler llvm portland nixos"}]},
        {"profile_id": "gh_1", "items": [{"context": "", "text": "pytorch bioinformatics genomics boston"}]},
    ]
    c = [
        {"profile_id": "hn_0", "items": [{"context": "", "text": "rust llvm compilers in portland"}]},
        {"profile_id": "hn_1", "items": [{"context": "", "text": "genomics bioinformatics pytorch boston"}]},
        {"profile_id": "hn_2", "items": [{"context": "", "text": "javascript react frontend"}]},
    ]
    rows, topk = run_jaccard_baseline(q, c, top_k=2)
    by_q = {r["query_id"]: r["candidate_id"] for r in rows}
    assert by_q == {"gh_0": "hn_0", "gh_1": "hn_1"}
    preds = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in rows]
    res = recall_at_precision(preds, {"gh_0": "hn_0", "gh_1": "hn_1"}, targets=(0.90,))
    assert res["90%"]["recall"] == pytest.approx(1.0)


def test_reason_parsers():
    assert parse_select_index("0", 50) is None
    assert parse_select_index("12", 50) == 11
    assert parse_select_index("Candidate 1", 50) == 0
    assert parse_select_index("99", 50) is None

    m, c = parse_verify_json('{"match": true, "confidence": 0.93, "key_overlaps": ["portland"]}')
    assert m is True and c == pytest.approx(0.93)
    m2, c2 = parse_verify_json('```json\n{"match": false, "confidence": 0.12}\n```')
    assert m2 is False and c2 == pytest.approx(0.12)
