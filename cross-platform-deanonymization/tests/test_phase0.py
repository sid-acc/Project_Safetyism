import time
from pathlib import Path

import orjson

from src.audit_feasibility import build_feasibility_report
from src.links import extract_links_from_github_profile, extract_links_from_text
from src.rate_limit import AdaptiveRateLimiter


def test_extract_links_hn_html():
    hn_about = (
        'Builder in Portland.<p>GitHub: <a href="https://github.com/alice-dev/cool-repo" rel="nofollow">'
        'https:&#x2F;&#x2F;github.com&#x2F;alice-dev&#x2F;...</a><p>'
        'Bluesky: @alice.bsky.social and https://bsky.app/profile/alice.dev<p>'
        'Mastodon: @alice@hachyderm.io | Twitter: https://x.com/alicedev<p>'
        'Ignore reserved: https://github.com/topics/python https://github.com/sponsors/foo'
    )
    res = extract_links_from_text(hn_about, is_html=True)
    assert res.github == ["alice-dev"]
    assert set(res.bluesky) == {"alice.bsky.social", "alice.dev"}
    assert res.mastodon == ["@alice@hachyderm.io"]
    assert res.twitter == ["alicedev"]


def test_extract_links_github_pages_and_social_accounts():
    gh_user = {
        "bio": "ML researcher. Blog: https://bob.github.io",
        "websiteUrl": "https://bobresearch.org",
        "socialAccounts": [
            {"provider": "BLUESKY", "url": "https://bsky.app/profile/bobresearch.org"},
            {"provider": "MASTODON", "url": "https://fedi.example.org/@bob"},
        ],
    }
    res = extract_links_from_github_profile(gh_user)
    assert res.github == ["bob"]
    assert res.bluesky == ["bobresearch.org"]
    assert res.mastodon == ["@bob@fedi.example.org"]


def test_adaptive_rate_limiter_quota_pacing():
    lim = AdaptiveRateLimiter(name="test", target_rps=10.0, concurrency=4, reserve_buffer=50)
    # 100 remaining with 50 reserve -> 50 safe budget over 100s => interval should slow to 2.0s
    lim._apply_quota_pacing(remaining=100, reset_epoch=time.time() + 100.0)
    assert lim._interval >= 1.9

    # Remaining below reserve buffer -> pause until reset
    before_pause = time.monotonic()
    lim._apply_quota_pacing(remaining=20, reset_epoch=time.time() + 60.0)
    assert lim._pause_until >= before_pause + 55.0


def test_build_feasibility_report(tmp_path: Path):
    hn_path = tmp_path / "hn_users.jsonl"
    gh_path = tmp_path / "github_users.jsonl"

    hn_rows = [
        {
            "username": "alice",
            "submitted_count": 120,
            "links": {"github": ["alice"], "bluesky": [], "mastodon": [], "twitter": ["alice_x"]},
        },
        {
            "username": "bob",
            "submitted_count": 80,
            "links": {"github": ["bob_gh"], "bluesky": ["bob.bsky.social"], "mastodon": ["@bob@hachyderm.io"], "twitter": []},
        },
        {
            "username": "inactive",
            "submitted_count": 5,
            "links": {"github": ["inactive"], "bluesky": [], "mastodon": [], "twitter": []},
        },
    ]
    gh_rows = [
        {
            "queried_login": "alice",
            "login": "alice",
            "issue_comment_total": 25,
            "described_repos_top10": 6,
            "links": {"bluesky": ["alice.bsky.social"], "mastodon": [], "twitter": []},
        },
        {
            "queried_login": "bob_gh",
            "login": "bob_gh",
            "issue_comment_total": 15,
            "described_repos_top10": 4,
            "links": {"bluesky": [], "mastodon": [], "twitter": []},
        },
    ]
    hn_path.write_bytes(b"\n".join(orjson.dumps(r) for r in hn_rows) + b"\n")
    gh_path.write_bytes(b"\n".join(orjson.dumps(r) for r in gh_rows) + b"\n")

    bsky_map = {
        "alice.bsky.social": {
            "missing": False,
            "postsCount": 200,
            "sample_original_posts": 40,
            "sample_non_url_prose": 32,
            "sample_github_url_posts": 2,
        },
        "bob.bsky.social": {
            "missing": False,
            "postsCount": 4,  # Ghost account -> fails active threshold
            "sample_original_posts": 4,
            "sample_non_url_prose": 3,
            "sample_github_url_posts": 0,
        },
    }
    rep = build_feasibility_report(hn_path, gh_path, bsky_map)
    assert rep["funnel"]["hn_active"] == 2
    assert rep["funnel"]["hn_to_github_valid"] == 2
    assert rep["third_platform_overlap_among_hn_gh"]["bluesky_triples_total"] == 2
    assert rep["third_platform_overlap_among_hn_gh"]["bluesky_triples_active"] == 1
    assert rep["third_platform_overlap_among_hn_gh"]["bluesky_discovery_paths"]["hn->github->bluesky"] == 1
    assert rep["third_platform_overlap_among_hn_gh"]["bluesky_discovery_paths"]["hn->both"] == 1
    assert rep["third_platform_overlap_among_hn_gh"]["mastodon_triples_total"] == 1
    assert rep["handle_reuse"]["exact_hn_github_reuse_pct"] == 50.0
