import numpy as np

from src.match_three_way import score_candidate_triangles


def test_score_candidate_triangles_picks_mutually_consistent_triple():
    # Unit vectors in R^3:
    # bsky query is [1, 0, 0]
    # True HN (idx 1) and True GH (idx 2) both align strongly with bsky AND each other
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    h_mat = np.array(
        [
            [0.6, 0.8, 0.0],   # idx 0: somewhat close to b, orthogonal to g=2
            [0.9, 0.435, 0.0], # idx 1: true HN
        ],
        dtype=np.float32,
    )
    h_mat /= np.linalg.norm(h_mat, axis=1, keepdims=True)
    g_mat = np.array(
        [
            [0.6, -0.8, 0.0],  # idx 0: opposite side of h=0
            [0.0, 0.0, 1.0],   # idx 1: unrelated
            [0.9, 0.435, 0.0], # idx 2: true GH (matches b AND h=1!)
        ],
        dtype=np.float32,
    )
    g_mat /= np.linalg.norm(g_mat, axis=1, keepdims=True)

    ranked = score_candidate_triangles(
        b, h_mat, g_mat, np.array([0, 1]), np.array([0, 1, 2])
    )
    best_h, best_g, best_score = ranked[0]
    assert (best_h, best_g) == (1, 2)
    assert best_score > 2.7
