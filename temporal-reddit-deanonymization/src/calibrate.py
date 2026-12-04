"""Calibrate stage: 15-round Swiss-system tournament with Bradley-Terry ratings (Algorithm 1)."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from prompts.temporal_reddit import DEFAULT_PAIRWISE_FEW_SHOT, PAIRWISE_COMPARISON_PROMPT
from src.cache import ResponseCache, sha256_text
from src.evaluate import Prediction, format_metrics_table, recall_at_precision
from src.extract import LLMTextClient


def fit_bradley_terry(
    n_items: int,
    outcomes: list[tuple[int, int]],
    *,
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """Fit L2-regularized Bradley-Terry ratings r via L-BFGS-B.

    Each element of `outcomes` is (winner_idx, loser_idx).
    Minimizes sum_{(w,l)} log(1 + exp(-(r_w - r_l))) + 0.5 * l2_reg * ||r||^2.
    """
    if n_items == 0:
        return np.zeros(0, dtype=np.float64)
    if not outcomes:
        return np.zeros(n_items, dtype=np.float64)

    winners = np.fromiter((w for w, _ in outcomes), dtype=np.int64, count=len(outcomes))
    losers = np.fromiter((l for _, l in outcomes), dtype=np.int64, count=len(outcomes))

    def loss_and_grad(r: np.ndarray) -> tuple[float, np.ndarray]:
        diff = r[winners] - r[losers]
        loss = float(np.sum(np.logaddexp(0.0, -diff)) + 0.5 * l2_reg * np.dot(r, r))
        # d/d(diff) log(1 + exp(-diff)) = -sigmoid(-diff) = -(1 / (1 + exp(diff)))
        # Compute sigmoid(-diff) stably
        prob_loss = np.where(
            diff >= 0,
            np.exp(-diff) / (1.0 + np.exp(-diff)),
            1.0 / (1.0 + np.exp(diff)),
        )
        grad = l2_reg * r
        np.add.at(grad, winners, -prob_loss)
        np.add.at(grad, losers, prob_loss)
        return loss, grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(n_items, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
    )
    ratings = res.x
    # Center ratings at 0 for readability
    return ratings - float(np.mean(ratings))


def swiss_pair_round(
    ratings: np.ndarray,
    played_pairs: set[tuple[int, int]],
    *,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Pair items of similar rating, avoiding repeat matchups whenever possible."""
    n = len(ratings)
    # Tiny deterministic jitter breaks exact ties (including Round 0 where all ratings are 0)
    order = sorted(range(n), key=lambda i: (float(ratings[i]), rng.random()), reverse=True)
    used = [False] * n
    pairings: list[tuple[int, int]] = []

    for pos_a, a in enumerate(order):
        if used[a]:
            continue
        chosen_b: int | None = None
        fallback_b: int | None = None
        for b in order[pos_a + 1 :]:
            if used[b]:
                continue
            if fallback_b is None:
                fallback_b = b
            key = (a, b) if a < b else (b, a)
            if key not in played_pairs:
                chosen_b = b
                break
        partner = chosen_b if chosen_b is not None else fallback_b
        if partner is not None:
            used[a] = True
            used[partner] = True
            pairings.append((a, partner))

    return pairings


def parse_ab_choice(text: str) -> str | None:
    """Parse an LLM A/B comparison response strictly."""
    cleaned = text.strip().upper()
    if cleaned in ("A", "B"):
        return cleaned
    for token in ("**A**", "MATCH A", "ANSWER: A", "A:"):
        if cleaned.startswith(token):
            return "A"
    for token in ("**B**", "MATCH B", "ANSWER: B", "B:"):
        if cleaned.startswith(token):
            return "B"
    # Fallback: first standalone A or B
    for ch in cleaned:
        if ch in ("A", "B"):
            return ch
    return None


@dataclass
class MatchItem:
    query_id: str
    candidate_id: str
    query_summary: str
    candidate_summary: str
    base_score: float


async def run_swiss_tournament(
    items: list[MatchItem],
    *,
    provider: str = "google",
    model: str = "gemini-3-flash-preview",
    n_rounds: int = 15,
    concurrency: int = 20,
    seed: int = 42,
    few_shot_examples: str = DEFAULT_PAIRWISE_FEW_SHOT,
    base_url: str | None = None,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> np.ndarray:
    """Execute Algorithm 1 (N-round Swiss tournament with Bradley-Terry rating updates)."""
    n = len(items)
    if n < 2:
        return np.zeros(n, dtype=np.float64)

    rng = random.Random(seed)
    cache = ResponseCache(cache_path)
    prompt_hash = sha256_text(PAIRWISE_COMPARISON_PROMPT + few_shot_examples)
    llm = LLMTextClient(provider=provider, concurrency=concurrency, base_url=base_url)

    ratings = np.zeros(n, dtype=np.float64)
    played_pairs: set[tuple[int, int]] = set()
    outcomes: list[tuple[int, int]] = []

    async def judge_pair(idx_a: int, idx_b: int) -> tuple[int, int] | None:
        # Randomize A/B presentation order to cancel position bias
        swap = rng.random() < 0.5
        shown_a, shown_b = (idx_b, idx_a) if swap else (idx_a, idx_b)
        item_a = items[shown_a]
        item_b = items[shown_b]

        cache_key = f"{item_a.query_id}:{item_a.candidate_id}__vs__{item_b.query_id}:{item_b.candidate_id}"
        cached = cache.get_text("calibrate_pairwise", f"{provider}:{model}", prompt_hash, cache_key)

        if cached is not None:
            raw = cached
        else:
            prompt = PAIRWISE_COMPARISON_PROMPT.format(
                few_shot_examples=few_shot_examples,
                candidate_a_query=item_a.query_summary,
                candidate_a_target=item_a.candidate_summary,
                candidate_b_query=item_b.query_summary,
                candidate_b_target=item_b.candidate_summary,
            )
            raw = await llm.generate(model, prompt, max_tokens=64, thinking="minimal")
            cache.set_text("calibrate_pairwise", f"{provider}:{model}", prompt_hash, cache_key, raw)

        choice = parse_ab_choice(raw)
        if choice == "A":
            return (shown_a, shown_b)
        if choice == "B":
            return (shown_b, shown_a)
        return None

    try:
        for round_idx in range(1, n_rounds + 1):
            pairings = swiss_pair_round(ratings, played_pairs, rng=rng)
            for a, b in pairings:
                played_pairs.add((a, b) if a < b else (b, a))

            tasks = [judge_pair(a, b) for a, b in pairings]
            round_results = []
            for coro in tqdm(
                asyncio.as_completed(tasks),
                total=len(tasks),
                desc=f"Swiss round {round_idx}/{n_rounds}",
            ):
                res = await coro
                if res is not None:
                    round_results.append(res)

            outcomes.extend(round_results)
            ratings = fit_bradley_terry(n, outcomes)
    finally:
        cache.close()

    return ratings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Swiss-system Bradley-Terry calibration (Sec. 6)")
    parser.add_argument("--reason-predictions", type=Path, required=True)
    parser.add_argument("--query-summaries", type=Path, required=True)
    parser.add_argument("--candidate-summaries", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out-predictions", type=Path, required=True)
    parser.add_argument("--provider", choices=("google", "openai"), default="google")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", type=str, default=None)
    args = parser.parse_args()

    model = args.model or (
        "gemini-3.8-flash" if args.provider == "google" else "gpt-5-mini-2025-08-07"
    )

    q_sum = {
        json.loads(l)["profile_id"]: json.loads(l)["summary"]
        for l in args.query_summaries.read_text().splitlines()
        if l.strip()
    }
    c_sum = {
        json.loads(l)["profile_id"]: json.loads(l)["summary"]
        for l in args.candidate_summaries.read_text().splitlines()
        if l.strip()
    }

    gt = json.loads(args.ground_truth.read_text())["matches"]
    matchable_ids = {q for q, c in gt.items() if c is not None}

    items: list[MatchItem] = []
    for line in args.reason_predictions.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["query_id"]
        cid = row.get("candidate_id")
        if qid not in matchable_ids or cid is None:
            continue
        if qid not in q_sum or cid not in c_sum:
            continue
        items.append(
            MatchItem(
                query_id=qid,
                candidate_id=cid,
                query_summary=q_sum[qid],
                candidate_summary=c_sum[cid],
                base_score=float(row.get("confidence", 0.0)),
            )
        )

    ratings = asyncio.run(
        run_swiss_tournament(
            items,
            provider=args.provider,
            model=model,
            n_rounds=args.rounds,
            concurrency=args.concurrency,
            seed=args.seed,
            base_url=args.base_url,
        )
    )

    args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
    preds: list[Prediction] = []
    with args.out_predictions.open("w") as f:
        for item, rating in zip(items, ratings):
            f.write(
                json.dumps(
                    {
                        "query_id": item.query_id,
                        "candidate_id": item.candidate_id,
                        "confidence": float(rating),
                        "base_score": item.base_score,
                    }
                )
                + "\n"
            )
            preds.append(Prediction(item.query_id, item.candidate_id, float(rating)))

    print(format_metrics_table("Search+Reason+Calibrate", recall_at_precision(preds, gt)))


if __name__ == "__main__":
    main()
