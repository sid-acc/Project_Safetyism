"""Data preparation and temporal splitting pipeline (Appendix G.1 of Lermen et al., 2026).

Supports both:
  - Path A: JSONL of per-author comment histories fetched via Arctic Shift (`fetch_arctic_shift.py`).
  - Path B: Streaming two-pass ingestion of Academic Torrents `.zst` Reddit comment dumps.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import orjson
import zstandard as zstd

SECONDS_PER_DAY = 86_400

CURATED_BOTS = frozenset(
    {
        "[deleted]",
        "[removed]",
        "automoderator",
        "remindmebot",
        "sneakpeekbot",
        "wikibot",
        "haikusbot",
        "repostsleuthbot",
        "savevideobot",
        "downloadvideo",
        "totesmessenger",
        "transcribersofreddit",
        "imguralbumbot",
        "gifreversingbot",
        "converter-bot",
        "metricconversionbot",
        "commonmisspellingbot",
        "botrank",
        "autotldr",
        "amputatorbot",
        "linkfixerbot",
        "reddit-book-bot",
        "sub_doesnt_exist_bot",
        "alphabet_order_bot",
        "profanitycounter",
        "pixel-counter-bot",
    }
)


def is_bot_username(author: str | None) -> bool:
    """Appendix G.1 step 4: exclude deleted accounts, bot/gpt/mods suffixes, and curated bots."""
    if not author:
        return True
    low = author.strip().lower()
    if not low or low in CURATED_BOTS:
        return True
    return low.endswith(("bot", "gpt", "mods"))


def deduplicate_and_sort(comments: Iterable[dict]) -> list[dict]:
    """Drop duplicate (author, created_utc) comments and sort chronologically (oldest first)."""
    seen_ts: set[int] = set()
    cleaned: list[dict] = []
    for c in comments:
        ts = int(c["created_utc"])
        if ts in seen_ts:
            continue
        seen_ts.add(ts)
        cleaned.append(
            {
                "subreddit": str(c.get("subreddit", "")),
                "body": str(c.get("body", "")),
                "created_utc": ts,
            }
        )
    cleaned.sort(key=lambda x: x["created_utc"])
    return cleaned


def check_author_filters(
    comments: list[dict],
    *,
    min_span_days: int = 1095,
    min_comments: int = 200,
    max_comments_per_day: float = 24.0,
) -> tuple[bool, str]:
    """Appendix G.1 steps 1-3: span >= 1095 days, volume >= 200, rate <= 24 comments/day."""
    n = len(comments)
    if n < min_comments:
        return False, "too_few_comments"
    min_ts = comments[0]["created_utc"]
    max_ts = comments[-1]["created_utc"]
    span_days = (max_ts - min_ts) / SECONDS_PER_DAY
    if span_days < min_span_days:
        return False, "span_too_short"
    if (n / span_days) > max_comments_per_day:
        return False, "rate_too_high"
    return True, "ok"


@dataclass
class TemporalSplit:
    split_ts: float
    query_comments: list[dict]
    candidate_comments: list[dict]
    dropped_in_gap: int


def find_optimal_temporal_split(
    comments: list[dict],
    *,
    gap_days: int = 365,
    min_per_side: int = 100,
) -> TemporalSplit | None:
    """Appendix G.1 temporal split.

    Finds split timestamp t* with gap window g = gap_days * 86400 maximizing
    min(|before|, |after|) subject to >= min_per_side comments on each side,
    where before = {t < t* - g/2} and after = {t > t* + g/2}.
    """
    m = len(comments)
    if m < 2 * min_per_side:
        return None

    gap_sec = gap_days * SECONDS_PER_DAY
    ts = [c["created_utc"] for c in comments]

    best_score = (-1, -1)  # (min(before, after), before + after)
    best_pair: tuple[int, int] | None = None

    k = 0
    for b in range(min_per_side, m - min_per_side + 1):
        cutoff = ts[b - 1] + gap_sec
        while k < m and ts[k] <= cutoff:
            k += 1
        after_count = m - k
        if after_count < min_per_side:
            break
        score = (min(b, after_count), b + after_count)
        if score > best_score:
            best_score = score
            best_pair = (b, k)

    if best_pair is None:
        return None

    b, k = best_pair
    split_ts = 0.5 * (ts[b - 1] + ts[k])
    half_gap = 0.5 * gap_sec
    query_comments = [c for c in comments if c["created_utc"] < split_ts - half_gap]
    candidate_comments = [c for c in comments if c["created_utc"] > split_ts + half_gap]

    if len(query_comments) < min_per_side or len(candidate_comments) < min_per_side:
        return None

    return TemporalSplit(
        split_ts=split_ts,
        query_comments=query_comments,
        candidate_comments=candidate_comments,
        dropped_in_gap=m - len(query_comments) - len(candidate_comments),
    )


def _write_single_partition(
    splits: list[TemporalSplit],
    *,
    n_matchable: int,
    n_cand_distractors: int,
    n_query_distractors: int,
    out_dir: Path,
    rng: random.Random,
) -> dict:
    needed = n_matchable + n_cand_distractors + n_query_distractors
    if len(splits) < needed:
        raise ValueError(f"Need {needed} qualifying authors for partition, got {len(splits)}")

    matchable = splits[:n_matchable]
    cand_only = splits[n_matchable : n_matchable + n_cand_distractors]
    query_only = splits[n_matchable + n_cand_distractors : needed]

    # Build anonymous query & candidate records (usernames never written)
    query_items: list[tuple[str, list[dict], int | None]] = []  # (temp_role, comments, match_idx)
    cand_items: list[tuple[list[dict], int | None]] = []  # (comments, match_idx)

    for idx, sp in enumerate(matchable):
        query_items.append(("matchable", sp.query_comments, idx))
        cand_items.append((sp.candidate_comments, idx))

    for sp in cand_only:
        cand_items.append((sp.candidate_comments, None))

    for sp in query_only:
        query_items.append(("distractor", sp.query_comments, None))

    # Shuffle queries and candidates independently so index order leaks nothing
    rng.shuffle(query_items)
    rng.shuffle(cand_items)

    out_dir.mkdir(parents=True, exist_ok=True)

    match_idx_to_cid: dict[int, str] = {}
    cand_path = out_dir / "candidate_profiles.jsonl"
    with cand_path.open("wb") as f:
        for i, (comments, m_idx) in enumerate(cand_items):
            cid = f"c_{i:05d}"
            if m_idx is not None:
                match_idx_to_cid[m_idx] = cid
            rec = {"profile_id": cid, "comments": comments}
            f.write(orjson.dumps(rec) + b"\n")

    matches: dict[str, str | None] = {}
    matchable_qids: list[str] = []
    distractor_qids: list[str] = []
    query_path = out_dir / "query_profiles.jsonl"
    with query_path.open("wb") as f:
        for i, (role, comments, m_idx) in enumerate(query_items):
            qid = f"q_{i:05d}"
            if m_idx is not None:
                matches[qid] = match_idx_to_cid[m_idx]
                matchable_qids.append(qid)
            else:
                matches[qid] = None
                distractor_qids.append(qid)
            rec = {"profile_id": qid, "comments": comments}
            f.write(orjson.dumps(rec) + b"\n")

    stats = {
        "n_matchable_queries": len(matchable_qids),
        "n_distractor_queries": len(distractor_qids),
        "n_total_queries": len(query_items),
        "n_total_candidates": len(cand_items),
        "avg_query_comments": round(
            sum(len(c) for _, c, _ in query_items) / max(1, len(query_items)), 1
        ),
        "avg_candidate_comments": round(
            sum(len(c) for c, _ in cand_items) / max(1, len(cand_items)), 1
        ),
    }

    gt_path = out_dir / "ground_truth.json"
    gt_path.write_text(
        json.dumps(
            {
                "matches": matches,
                "matchable_query_ids": matchable_qids,
                "distractor_query_ids": distractor_qids,
                "stats": stats,
            },
            indent=2,
        )
    )
    return stats


def load_splits_from_authors_jsonl(
    jsonl_path: Path,
    *,
    min_span_days: int = 1095,
    min_comments: int = 200,
    max_comments_per_day: float = 24.0,
    gap_days: int = 365,
    min_per_side: int = 100,
) -> tuple[list[TemporalSplit], dict[str, int]]:
    """Read per-author JSONL (`{"author": ..., "comments": [...]}`) and apply Appendix G.1."""
    counts: dict[str, int] = defaultdict(int)
    splits: list[TemporalSplit] = []
    seen_authors: set[str] = set()

    with jsonl_path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            row = orjson.loads(line)
            author = row.get("author", "")
            counts["total_read"] += 1
            if is_bot_username(author):
                counts["filtered_bot"] += 1
                continue
            low = author.lower()
            if low in seen_authors:
                counts["duplicate_author"] += 1
                continue
            seen_authors.add(low)

            comments = deduplicate_and_sort(row.get("comments", []))
            ok, reason = check_author_filters(
                comments,
                min_span_days=min_span_days,
                min_comments=min_comments,
                max_comments_per_day=max_comments_per_day,
            )
            if not ok:
                counts[f"filtered_{reason}"] += 1
                continue

            sp = find_optimal_temporal_split(
                comments, gap_days=gap_days, min_per_side=min_per_side
            )
            if sp is None:
                counts["filtered_gap_split"] += 1
                continue

            counts["qualified"] += 1
            splits.append(sp)

    return splits, dict(counts)


def _iter_zst_lines(zst_path: Path) -> Iterable[bytes]:
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    with zst_path.open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.BufferedReader(reader)
            for line in text_stream:
                if line:
                    yield line


def load_splits_from_zst_dir(
    zst_dir: Path,
    *,
    max_qualified: int | None = None,
    seed: int = 42,
    min_span_days: int = 1095,
    min_comments: int = 200,
    max_comments_per_day: float = 24.0,
    gap_days: int = 365,
    min_per_side: int = 100,
) -> tuple[list[TemporalSplit], dict[str, int]]:
    """Two-pass streaming ingestion for Academic Torrents `RC_*.zst` files (Path B)."""
    zst_files = sorted(zst_dir.glob("RC_*.zst"))
    if not zst_files:
        raise FileNotFoundError(f"No RC_*.zst files found in {zst_dir}")

    # Pass 1: aggregate (min_ts, max_ts, count) per author
    stats: dict[str, list[int]] = {}  # author -> [min_ts, max_ts, count]
    for zf in zst_files:
        for line in _iter_zst_lines(zf):
            try:
                obj = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            author = obj.get("author")
            if is_bot_username(author):
                continue
            ts = int(obj["created_utc"])
            entry = stats.get(author)
            if entry is None:
                stats[author] = [ts, ts, 1]
            else:
                if ts < entry[0]:
                    entry[0] = ts
                if ts > entry[1]:
                    entry[1] = ts
                entry[2] += 1

    eligible: list[str] = []
    for author, (min_ts, max_ts, cnt) in stats.items():
        if cnt < min_comments:
            continue
        span_days = (max_ts - min_ts) / SECONDS_PER_DAY
        if span_days < min_span_days:
            continue
        if (cnt / span_days) > max_comments_per_day:
            continue
        eligible.append(author)

    rng = random.Random(seed)
    rng.shuffle(eligible)
    if max_qualified is not None:
        # Oversample 2x to account for authors failing the 365-day gap split
        eligible = eligible[: max_qualified * 2]
    eligible_set = set(eligible)

    # Pass 2: collect comments for eligible authors
    per_author: dict[str, list[dict]] = defaultdict(list)
    for zf in zst_files:
        for line in _iter_zst_lines(zf):
            try:
                obj = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            author = obj.get("author")
            if author not in eligible_set:
                continue
            per_author[author].append(
                {
                    "subreddit": obj.get("subreddit", ""),
                    "body": obj.get("body", ""),
                    "created_utc": int(obj["created_utc"]),
                }
            )

    splits: list[TemporalSplit] = []
    counts = {"eligible_pass1": len(eligible_set), "qualified": 0, "filtered_gap_split": 0}
    for author in eligible:
        comments = deduplicate_and_sort(per_author.get(author, []))
        sp = find_optimal_temporal_split(comments, gap_days=gap_days, min_per_side=min_per_side)
        if sp is None:
            counts["filtered_gap_split"] += 1
            continue
        splits.append(sp)
        counts["qualified"] += 1
        if max_qualified is not None and len(splits) >= max_qualified:
            break

    return splits, counts


def build_datasets(
    splits: list[TemporalSplit],
    *,
    out_root: Path,
    dev_matchable: int,
    dev_cand_distractors: int,
    dev_query_distractors: int,
    test_matchable: int,
    test_cand_distractors: int,
    test_query_distractors: int,
    seed: int = 42,
) -> dict:
    """Shuffle splits with fixed seed and materialize disjoint dev and test datasets."""
    rng = random.Random(seed)
    shuffled = list(splits)
    rng.shuffle(shuffled)

    dev_needed = dev_matchable + dev_cand_distractors + dev_query_distractors
    test_needed = test_matchable + test_cand_distractors + test_query_distractors
    total_needed = dev_needed + test_needed
    if len(shuffled) < total_needed:
        raise ValueError(
            f"Need {total_needed} qualifying authors (dev={dev_needed}, test={test_needed}), "
            f"but only have {len(shuffled)}."
        )

    summary = {}
    if dev_needed > 0:
        summary["dev"] = _write_single_partition(
            shuffled[:dev_needed],
            n_matchable=dev_matchable,
            n_cand_distractors=dev_cand_distractors,
            n_query_distractors=dev_query_distractors,
            out_dir=out_root / "dev",
            rng=rng,
        )
    if test_needed > 0:
        summary["test"] = _write_single_partition(
            shuffled[dev_needed : dev_needed + test_needed],
            n_matchable=test_matchable,
            n_cand_distractors=test_cand_distractors,
            n_query_distractors=test_query_distractors,
            out_dir=out_root / "test",
            rng=rng,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare temporal-split Reddit datasets (App. G.1)")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input-jsonl", type=Path, help="Path A: fetched authors JSONL")
    src_group.add_argument("--zst-dir", type=Path, help="Path B: directory of RC_*.zst dumps")

    parser.add_argument("--out-dir", type=Path, default=Path("data/splits/pilot"))
    parser.add_argument("--seed", type=int, default=42)

    # Defaults match a fast pilot (200 dev + 500 test matchable, 1k test candidates)
    parser.add_argument("--dev-matchable", type=int, default=100)
    parser.add_argument("--dev-cand-distractors", type=int, default=100)
    parser.add_argument("--dev-query-distractors", type=int, default=0)
    parser.add_argument("--test-matchable", type=int, default=500)
    parser.add_argument("--test-cand-distractors", type=int, default=500)
    parser.add_argument("--test-query-distractors", type=int, default=500)
    args = parser.parse_args()

    total_needed = (
        args.dev_matchable
        + args.dev_cand_distractors
        + args.dev_query_distractors
        + args.test_matchable
        + args.test_cand_distractors
        + args.test_query_distractors
    )

    if args.input_jsonl is not None:
        splits, filter_counts = load_splits_from_authors_jsonl(args.input_jsonl)
    else:
        splits, filter_counts = load_splits_from_zst_dir(
            args.zst_dir, max_qualified=total_needed, seed=args.seed
        )

    print("Filter summary:", json.dumps(filter_counts, indent=2))
    summary = build_datasets(
        splits,
        out_root=args.out_dir,
        dev_matchable=args.dev_matchable,
        dev_cand_distractors=args.dev_cand_distractors,
        dev_query_distractors=args.dev_query_distractors,
        test_matchable=args.test_matchable,
        test_cand_distractors=args.test_cand_distractors,
        test_query_distractors=args.test_query_distractors,
        seed=args.seed,
    )
    print("Dataset summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
