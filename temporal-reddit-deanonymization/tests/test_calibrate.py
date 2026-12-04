import random

import numpy as np

from src.calibrate import fit_bradley_terry, parse_ab_choice, swiss_pair_round


def test_bradley_terry_recovers_ordering():
    # 50 items with true strengths 0..49; noisy Swiss tournament should correlate strongly
    rng = random.Random(7)
    n = 50
    true_strength = np.linspace(-3.0, 3.0, n)
    ratings = np.zeros(n)
    played: set[tuple[int, int]] = set()
    outcomes: list[tuple[int, int]] = []

    for _ in range(15):
        pairs = swiss_pair_round(ratings, played, rng=rng)
        assert len(pairs) == n // 2
        for a, b in pairs:
            played.add((a, b) if a < b else (b, a))
            p_a = 1.0 / (1.0 + np.exp(-(true_strength[a] - true_strength[b])))
            outcomes.append((a, b) if rng.random() < p_a else (b, a))
        ratings = fit_bradley_terry(n, outcomes)

    corr = float(np.corrcoef(true_strength, ratings)[0, 1])
    assert corr > 0.90


def test_swiss_pair_avoids_repeats():
    rng = random.Random(1)
    ratings = np.array([4.0, 3.0, 2.0, 1.0])
    played: set[tuple[int, int]] = set()
    r1 = swiss_pair_round(ratings, played, rng=rng)
    assert r1 == [(0, 1), (2, 3)]
    for a, b in r1:
        played.add((a, b) if a < b else (b, a))
    r2 = swiss_pair_round(ratings, played, rng=rng)
    # Next round should avoid repeating (0, 1) and (2, 3)
    assert set(tuple(sorted(p)) for p in r2).isdisjoint({(0, 1), (2, 3)})


def test_parse_ab_choice():
    assert parse_ab_choice("A") == "A"
    assert parse_ab_choice("  b  ") == "B"
    assert parse_ab_choice("**A**: MATCH A is better") == "A"
    assert parse_ab_choice("Answer: B") == "B"
