import numpy as np

from src.fetch_bluesky import collect_excluded_bluesky_handles
from src.match_three_way import (
    filter_colliding_bluesky_distractors,
    score_candidate_triangles,
)


def test_score_candidate_triangles_picks_mutually_consistent_triple():
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    h_mat = np.array(
        [
            [0.6, 0.8, 0.0],
            [0.9, 0.435, 0.0],
        ],
        dtype=np.float32,
    )
    h_mat /= np.linalg.norm(h_mat, axis=1, keepdims=True)
    g_mat = np.array(
        [
            [0.6, -0.8, 0.0],
            [0.0, 0.0, 1.0],
            [0.9, 0.435, 0.0],
        ],
        dtype=np.float32,
    )
    g_mat /= np.linalg.norm(g_mat, axis=1, keepdims=True)

    ranked = score_candidate_triangles(
        b, h_mat, g_mat, np.array([0, 1]), np.array([0, 1, 2]), top_n=5, max_per_node=2
    )
    best_h, best_g, best_score = ranked[0]
    assert (best_h, best_g) == (1, 2)
    assert best_score > 2.7


def test_score_candidate_triangles_enforces_diversity():
    rng = np.random.default_rng(0)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    h_mat = rng.normal(size=(10, 3)).astype(np.float32)
    h_mat /= np.linalg.norm(h_mat, axis=1, keepdims=True)
    g_mat = rng.normal(size=(10, 3)).astype(np.float32)
    g_mat /= np.linalg.norm(g_mat, axis=1, keepdims=True)

    ranked = score_candidate_triangles(
        b, h_mat, g_mat, np.arange(10), np.arange(10), top_n=15, max_per_node=2
    )
    assert len(ranked) == 15
    from collections import Counter

    assert max(Counter(h for h, _, _ in ranked).values()) <= 2
    assert max(Counter(g for _, g, _ in ranked).values()) <= 2


def test_distractor_alt_account_hygiene():
    entities = {
        "e_1": {
            "github": "gh_1",
            "hn": "hn_1",
            "bluesky": "bsky_1",
            "_bluesky_handle": "alice.engineer",
        }
    }
    blocklists = {
        "gh_1": {"handles": ["alice"], "domains": ["https://alice.io/about", "alice.engineer"]},
        "bsky_1": {"handles": ["alice.engineer"]},
        "bsky_alt": {"handles": ["alice.io"]},  # Project/alt account!
        "bsky_clean": {"handles": ["bob.bsky.social"]},
    }
    excluded = collect_excluded_bluesky_handles(entities, blocklists)
    assert "alice.io" in excluded
    assert "alice.engineer" in excluded
    assert "alice.bsky.social" in excluded

    gt = {"entities": entities}
    summaries = [
        {"profile_id": "bsky_1", "summary": "a"},
        {"profile_id": "bsky_alt", "summary": "a2"},
        {"profile_id": "bsky_clean", "summary": "b"},
    ]
    kept, dropped = filter_colliding_bluesky_distractors(summaries, gt, blocklists)
    assert [r["profile_id"] for r in kept] == ["bsky_1", "bsky_clean"]
    assert dropped == ["bsky_alt"]
