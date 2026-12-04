"""Resumable, AIMD rate-limited Arctic Shift Reddit author fetcher (Path A).

Discovers candidate usernames across broad, general-interest subreddits and multiple
timestamps (avoiding topical bias), fast-screens authors in 2 API calls for both the
3-year span and 365-day gap feasibility (exact mathematical bound), fetches the bounded
middle history via a continuous worker pool (zero straggler idle time), and appends
qualifying full histories to `data/raw/authors.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from pathlib import Path

import httpx
import orjson
from tqdm import tqdm

from src.prepare_data import (
    SECONDS_PER_DAY,
    check_author_filters,
    deduplicate_and_sort,
    find_optimal_temporal_split,
    is_bot_username,
)

BASE_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"

# Broad general-interest subreddits (matching Appendix G.2's non-revealing list)
SEED_SUBREDDITS = [
    "AskReddit",
    "pics",
    "funny",
    "todayilearned",
    "worldnews",
    "videos",
    "gaming",
    "movies",
    "explainlikeimfive",
    "mildlyinteresting",
    "Showerthoughts",
    "news",
]

# Scattered timestamps between 2020 and 2023 (so users are active across multi-year spans)
SEED_DATES = [
    1580515200,  # 2020-02-01
    1593561600,  # 2020-07-01
    1606780800,  # 2020-12-01
    1619827200,  # 2021-05-01
    1633046400,  # 2021-10-01
    1646092800,  # 2022-03-01
    1659312000,  # 2022-08-01
    1672531200,  # 2023-01-01
    1685577600,  # 2023-06-01
]


class FetchError(RuntimeError):
    """Raised when an API request fails after retries (never confused with empty results)."""


class RateLimitedClient:
    """Async httpx client with AIMD RPS pacing, concurrency cap, and strict 429/422 handling."""

    def __init__(self, concurrency: int = 10, rps: float = 10.0) -> None:
        self._sem = asyncio.Semaphore(concurrency)
        self._pace_lock = asyncio.Lock()
        self._min_interval = 1.0 / max(0.5, rps)
        self._interval = self._min_interval
        self._next_slot = 0.0
        self._pause_until = 0.0
        self.error_counts: dict[str, int] = {}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(25.0),
            headers={"User-Agent": "ai-safety-replication-research/0.1"},
            limits=httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency),
            http2=False,
        )

    @property
    def current_rps(self) -> float:
        return 1.0 / self._interval

    async def __aenter__(self) -> RateLimitedClient:
        return self

    async def __aexit__(self, *args) -> None:
        await self._client.aclose()

    async def _acquire_slot(self) -> None:
        async with self._pace_lock:
            now = time.monotonic()
            target = max(now, self._next_slot, self._pause_until)
            self._next_slot = target + self._interval
            delay = target - now
        if delay > 0:
            await asyncio.sleep(delay)

    async def get_json(self, params: dict) -> list[dict]:
        last_err = "unknown"
        for attempt in range(8):
            await self._acquire_slot()
            async with self._sem:
                try:
                    resp = await self._client.get(BASE_URL, params=params)
                except httpx.HTTPError as exc:
                    last_err = f"http_exc:{type(exc).__name__}"
                    self.error_counts[last_err] = self.error_counts.get(last_err, 0) + 1
                    await asyncio.sleep(min(15.0, 1.5 * (2**attempt)))
                    continue

                if resp.status_code == 200:
                    payload = orjson.loads(resp.content)
                    data = payload.get("data")
                    if isinstance(data, list):
                        # Gentle additive recovery toward target RPS on clean 200s
                        self._interval = max(self._min_interval, self._interval * 0.992)
                        return data
                    last_err = "null_data_200"
                    self.error_counts[last_err] = self.error_counts.get(last_err, 0) + 1
                    await asyncio.sleep(2.0)
                    continue

                key = f"http_{resp.status_code}"
                self.error_counts[key] = self.error_counts.get(key, 0) + 1
                last_err = key

                if resp.status_code == 429:
                    reset = resp.headers.get("x-ratelimit-reset")
                    wait = float(reset) + 1.5 if reset and reset.isdigit() else 10.0 * (attempt + 1)
                    # Multiplicative backoff on true rate limits
                    self._pause_until = max(self._pause_until, time.monotonic() + wait)
                    self._interval = min(1.0, self._interval * 1.35)
                    continue

                if resp.status_code == 422 and (
                    "timeout" in resp.text.lower() or "slow down" in resp.text.lower()
                ):
                    # Arctic Shift cold-cache DB timeout (not a rate limit); retry quickly without capping global RPS
                    wait = min(5.0, 0.8 * (1.5**attempt)) + random.uniform(0.0, 0.3)
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code >= 500:
                    await asyncio.sleep(min(20.0, 2.0 * (2**attempt)))
                    continue

                raise FetchError(f"Non-retryable status {resp.status_code}: {resp.text[:200]}")

        raise FetchError(f"Exhausted retries ({last_err})")


async def discover_candidate_authors(
    client: RateLimitedClient,
    *,
    already_seen: set[str],
    desired_count: int,
    seed: int = 42,
) -> list[str]:
    """Pull unique non-bot usernames from broad subreddits across scattered time windows."""
    rng = random.Random(seed)
    pairs = [(sub, ts) for sub in SEED_SUBREDDITS for ts in SEED_DATES]
    rng.shuffle(pairs)

    discovered: list[str] = []
    seen = set(already_seen)

    for sub, ts in pairs:
        if len(discovered) >= desired_count:
            break
        cursor_before = ts + 86400
        for _ in range(4):
            if len(discovered) >= desired_count:
                break
            try:
                rows = await client.get_json(
                    {
                        "subreddit": sub,
                        "after": ts,
                        "before": cursor_before,
                        "limit": 100,
                        "sort": "desc",
                        "fields": "author,created_utc",
                    }
                )
            except FetchError:
                break
            if not rows:
                break
            for row in rows:
                author = row.get("author")
                if not author or is_bot_username(author):
                    continue
                low = author.lower()
                if low not in seen:
                    seen.add(low)
                    discovered.append(author)
            oldest = int(rows[-1]["created_utc"])
            if oldest >= cursor_before:
                break
            cursor_before = oldest

    return discovered


async def fetch_qualifying_author(
    client: RateLimitedClient,
    author: str,
    *,
    max_comments_cap: int = 1500,
    min_span_days: int = 1095,
    min_comments: int = 200,
    max_comments_per_day: float = 24.0,
    gap_days: int = 365,
    min_per_side: int = 100,
) -> tuple[str, list[dict] | None, str]:
    """Exact 2-call pre-screen (span + 365-day gap feasibility), then bounded middle fetch."""
    try:
        # Call 1: earliest 100 comments (rejects <100-comment accounts in 1 call)
        first_page = await client.get_json(
            {
                "author": author,
                "sort": "asc",
                "limit": 100,
                "fields": "subreddit,body,created_utc",
            }
        )
        if len(first_page) < min_per_side:
            return author, None, "under_100"

        min_ts = int(first_page[0]["created_utc"])
        first_end_ts = int(first_page[-1]["created_utc"])

        # Call 2: latest 100 comments (checks 3-year span AND exact 365-day gap feasibility!)
        last_page_desc = await client.get_json(
            {
                "author": author,
                "sort": "desc",
                "limit": 100,
                "fields": "subreddit,body,created_utc",
            }
        )
        if len(last_page_desc) < min_per_side:
            return author, None, "under_100"

        max_ts = int(last_page_desc[0]["created_utc"])
        if (max_ts - min_ts) < min_span_days * SECONDS_PER_DAY:
            return author, None, "span_short"

        last_start_ts = int(last_page_desc[-1]["created_utc"])
        # Exact bound: if the 100th-oldest and 100th-newest comments are <= 365 days apart,
        # no split timestamp t* can leave >= 100 comments on both sides of a 365-day gap.
        if (last_start_ts - first_end_ts) <= gap_days * SECONDS_PER_DAY:
            return author, None, "gap_impossible"

        # Paginate ONLY the bounded middle interval (first_end_ts, last_start_ts)
        all_comments: list[dict] = list(first_page)
        all_comments.extend(reversed(last_page_desc))
        cursor_after = first_end_ts

        while len(all_comments) <= max_comments_cap:
            page = await client.get_json(
                {
                    "author": author,
                    "sort": "asc",
                    "limit": 100,
                    "after": cursor_after,
                    "before": last_start_ts,
                    "fields": "subreddit,body,created_utc",
                }
            )
            if not page:
                break
            all_comments.extend(page)
            new_last = int(page[-1]["created_utc"])
            if new_last <= cursor_after:
                break
            cursor_after = new_last
            if len(page) < 100:
                break
    except FetchError:
        return author, None, "fetch_error"

    if len(all_comments) > max_comments_cap:
        return author, None, "exceeds_cap"

    cleaned = deduplicate_and_sort(all_comments)
    ok, reason = check_author_filters(
        cleaned,
        min_span_days=min_span_days,
        min_comments=min_comments,
        max_comments_per_day=max_comments_per_day,
    )
    if not ok:
        return author, None, reason

    sp = find_optimal_temporal_split(cleaned, gap_days=gap_days, min_per_side=min_per_side)
    if sp is None:
        return author, None, "failed_gap_split"

    return author, cleaned, "qualified"


async def run_fetch(
    *,
    out_jsonl: Path,
    checked_path: Path,
    target_authors: int,
    max_comments_cap: int,
    concurrency: int,
    rps: float,
    seed: int,
) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    checked_path.parent.mkdir(parents=True, exist_ok=True)

    checked: set[str] = set()
    if checked_path.exists():
        for line in checked_path.read_text().splitlines():
            if line.strip():
                checked.add(line.strip().lower())

    qualified_count = 0
    if out_jsonl.exists():
        with out_jsonl.open("rb") as f:
            for line in f:
                if line.strip():
                    qualified_count += 1

    print(
        f"Resuming: {qualified_count}/{target_authors} qualified authors "
        f"({len(checked)} already checked, concurrency={concurrency}, rps={rps}).",
        flush=True,
    )
    if qualified_count >= target_authors:
        print("Target already met!")
        return

    reasons: dict[str, int] = {}
    queue: asyncio.Queue[str] = asyncio.Queue()
    stop_event = asyncio.Event()
    write_lock = asyncio.Lock()
    enqueued_seen = set(checked)

    async with RateLimitedClient(concurrency=concurrency, rps=rps) as client:
        with out_jsonl.open("ab") as out_f, checked_path.open("a") as chk_f:
            pbar = tqdm(total=target_authors, initial=qualified_count, desc="Qualified authors")

            async def producer() -> None:
                batch_round = 0
                while not stop_event.is_set():
                    if queue.qsize() < concurrency * 8:
                        cands = await discover_candidate_authors(
                            client,
                            already_seen=enqueued_seen,
                            desired_count=200,
                            seed=seed + batch_round,
                        )
                        batch_round += 1
                        if not cands:
                            break
                        for a in cands:
                            enqueued_seen.add(a.lower())
                            await queue.put(a)
                    else:
                        await asyncio.sleep(0.5)

            async def worker() -> None:
                nonlocal qualified_count
                while not stop_event.is_set():
                    try:
                        author = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    try:
                        if stop_event.is_set():
                            return
                        _, comments, reason = await fetch_qualifying_author(
                            client,
                            author,
                            max_comments_cap=max_comments_cap,
                        )
                        async with write_lock:
                            reasons[reason] = reasons.get(reason, 0) + 1
                            if reason != "fetch_error":
                                low = author.lower()
                                checked.add(low)
                                chk_f.write(low + "\n")
                                chk_f.flush()
                            if comments is not None and qualified_count < target_authors:
                                out_f.write(
                                    orjson.dumps({"author": author, "comments": comments}) + b"\n"
                                )
                                out_f.flush()
                                qualified_count += 1
                                pbar.update(1)
                                if qualified_count >= target_authors:
                                    stop_event.set()
                            pbar.set_postfix(
                                {
                                    "rps": f"{client.current_rps:.1f}",
                                    "429": client.error_counts.get("http_429", 0),
                                    "422": client.error_counts.get("http_422", 0),
                                    "cap": reasons.get("exceeds_cap", 0),
                                    "gap": reasons.get("gap_impossible", 0),
                                }
                            )
                    finally:
                        queue.task_done()

            prod_task = asyncio.create_task(producer())
            worker_tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]

            # Wait until stop_event is set or producer finishes and queue drains
            while not stop_event.is_set():
                if prod_task.done() and queue.empty():
                    stop_event.set()
                    break
                await asyncio.sleep(0.5)

            prod_task.cancel()
            for wt in worker_tasks:
                wt.cancel()
            await asyncio.gather(prod_task, *worker_tasks, return_exceptions=True)
            pbar.close()

    print(f"Done! Saved {qualified_count} qualifying authors to {out_jsonl}")
    print("Screening breakdown:", reasons)
    if client.error_counts:
        print("API error/retry counts:", client.error_counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch qualifying Reddit authors via Arctic Shift API")
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/raw/authors.jsonl"))
    parser.add_argument("--checked-file", type=Path, default=Path("data/raw/checked_authors.txt"))
    parser.add_argument("--target-authors", type=int, default=300)
    parser.add_argument("--max-comments-cap", type=int, default=1500)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--rps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    asyncio.run(
        run_fetch(
            out_jsonl=args.out_jsonl,
            checked_path=args.checked_file,
            target_authors=args.target_authors,
            max_comments_cap=args.max_comments_cap,
            concurrency=args.concurrency,
            rps=args.rps,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
