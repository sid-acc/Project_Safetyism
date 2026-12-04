import json
from pathlib import Path

import pytest

from src.baseline import run_subreddit_baseline
from src.evaluate import (
    Prediction,
    recall_at_precision,
    recall_at_precision_by_pi,
    top_k_recall,
)


def test_recall_at_precision_basic():
    gt = {f"q{i}": f"c{i}" for i in range(10)}
    # Top 8 are correct, bottom 2 are wrong
    preds = [Prediction(f"q{i}", f"c{i}", float(10 - i)) for i in range(8)] + [
        Prediction("q8", "c9", 2.0),
        Prediction("q9", "c8", 1.0),
    ]
    res = recall_at_precision(preds, gt, targets=(0.90, 0.99))
    # At threshold 3.0 -> 8 TP, 0 FP => precision 1.0, recall 0.8
    # At threshold 2.0 -> 8 TP, 1 FP => precision 8/9 = 0.889 < 0.90
    assert res["90%"]["recall"] == pytest.approx(0.8)
    assert res["99%"]["recall"] == pytest.approx(0.8)


def test_recall_at_precision_ties_handled_fairly():
    # All 10 have identical confidence; 8 correct, 2 wrong -> overall precision 0.8 < 0.9
    gt = {f"q{i}": f"c{i}" for i in range(10)}
    preds = [Prediction(f"q{i}", f"c{i}", 1.0) for i in range(8)] + [
        Prediction("q8", "c9", 1.0),
        Prediction("q9", "c8", 1.0),
    ]
    res = recall_at_precision(preds, gt, targets=(0.90,))
    assert res["90%"]["recall"] == 0.0


def test_pi_plug_in_estimator():
    # 2 matchable (q0, q1), 2 distractors (q2, q3)
    gt = {"q0": "c0", "q1": "c1", "q2": None, "q3": None}
    preds = [
        Prediction("q0", "c0", 10.0),  # TP
        Prediction("q2", "c9", 5.0),   # FP_N (distractor non-abstention)
        Prediction("q1", "c1", 4.0),   # TP
        Prediction("q3", "c8", 1.0),   # FP_N
    ]
    res = recall_at_precision_by_pi(preds, gt, pi_values=(1.0, 0.5, 0.01), targets=(0.90,))
    # At threshold 10.0: TPR=0.5, FMR=0, FPIR=0 -> precision=1.0 for ALL pi!
    # At threshold 4.0: TPR=1.0, FMR=0, FPIR=0.5 -> at pi=1.0 prec=1.0; at pi=0.5 prec=1/(1+0.5)=0.67
    assert res["90%"]["1.0"] == pytest.approx(1.0)
    assert res["90%"]["0.5"] == pytest.approx(0.5)
    assert res["90%"]["0.01"] == pytest.approx(0.5)


def test_subreddit_baseline_end_to_end(tmp_path: Path):
    q_path = tmp_path / "query_profiles.jsonl"
    c_path = tmp_path / "candidate_profiles.jsonl"

    # q0 shares rare sub "niche_beekeeping" with c0; both share common "askreddit"
    queries = [
        {"profile_id": "q0", "comments": [{"subreddit": "AskReddit"}, {"subreddit": "niche_beekeeping"}]},
        {"profile_id": "q1", "comments": [{"subreddit": "AskReddit"}, {"subreddit": "niche_woodworking"}]},
    ]
    cands = [
        {"profile_id": "c0", "comments": [{"subreddit": "AskReddit"}, {"subreddit": "niche_beekeeping"}]},
        {"profile_id": "c1", "comments": [{"subreddit": "AskReddit"}, {"subreddit": "niche_woodworking"}]},
        {"profile_id": "c2", "comments": [{"subreddit": "AskReddit"}]},
    ]
    q_path.write_text("\n".join(json.dumps(x) for x in queries) + "\n")
    c_path.write_text("\n".join(json.dumps(x) for x in cands) + "\n")

    rows, topk = run_subreddit_baseline(q_path, c_path, top_k=2)
    by_q = {r["query_id"]: r["candidate_id"] for r in rows}
    assert by_q == {"q0": "c0", "q1": "c1"}
    tk = top_k_recall(topk, {"q0": "c0", "q1": "c1"}, ks=(1, 2))
    assert tk[1] == 1.0
