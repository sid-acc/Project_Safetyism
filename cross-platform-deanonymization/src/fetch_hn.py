"""Phase 0 Hacker News collector: Algolia author discovery + high-throughput Firebase bio scan."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import orjson
from tqdm import tqdm

from src.links import extract_links_from_text
from src.rate_limit import AdaptiveRateLimiter, RateLimitError

ALGOLIA_SEARCH_BY_DATE = "https://hn.algolia.com/api/v1/search_by_date"
FIREBASE_USER_URL = "https://hacker-news.firebaseio.com/v0/user/{username}.json"


async def discover_active_hn_authors(
    target_authors: int,
    *,
    already_seen: set[str],
    algolia_rps: float = 2.4,
) -> list[str]:
    """Discover unique active HN commenters via Algolia `hitsPerPage=1000` (~85% of 10k/hr cap)."""
    discovered: list[str] = []
    seen = set(already_seen)

    # Walk backwards in time from now across recent HN comment pages (1,000 hits per call!)
    cursor_ts = int(time.time())
    async with AdaptiveRateLimiter(
        name="hn_algolia", target_rps=algolia_rps, concurrency=2, http2=True
    ) as client:
        pbar = tqdm(total=target_authors, desc="HN discover authors")
        while len(discovered) < target_authors:
            data = await client.request_json(
                "GET",
                ALGOLIA_SEARCH_BY_DATE,
                params={
                    "tags": "comment",
                    "hitsPerPage": 1000,
                    "numericFilters": f"created_at_i<{cursor_ts}",
                },
            )
            if not data:
                break
            hits = data.get("hits") or []
            if not hits:
                break

            oldest_ts = cursor_ts
            added_this_page = 0
            for h in hits:
                ts = h.get("created_at_i")
                if isinstance(ts, int) and ts < oldest_ts:
                    oldest_ts = ts
                author = h.get("author")
                if not author or author in seen:
                    continue
                seen.add(author)
                discovered.append(author)
                added_this_page += 1
                if len(discovered) >= target_authors:
                    break

            pbar.update(added_this_page)
            if oldest_ts >= cursor_ts:
                cursor_ts -= 3600
            else:
                cursor_ts = oldest_ts
        pbar.close()

    return discovered


async def fetch_hn_profiles_firebase(
    usernames: list[str],
    out_jsonl: Path,
    *,
    target_rps: float = 60.0,
    concurrency: int = 30,
) -> dict[str, int]:
    """Fetch HN user bios/karma/activity counts via Firebase CDN with resumable JSONL output."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "fetched": 0,
        "errors": 0,
        "with_about": 0,
        "with_github": 0,
        "with_bluesky": 0,
        "with_mastodon": 0,
        "with_twitter": 0,
    }
    if not usernames:
        return stats

    queue: asyncio.Queue[str] = asyncio.Queue()
    for u in usernames:
        queue.put_nowait(u)

    write_lock = asyncio.Lock()

    async with AdaptiveRateLimiter(
        name="hn_firebase", target_rps=target_rps, concurrency=concurrency, http2=True
    ) as client:
        with out_jsonl.open("ab") as f:
            pbar = tqdm(total=len(usernames), desc="HN Firebase bios")

            async def worker() -> None:
                while True:
                    try:
                        u = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        raw = await client.request_json(
                            "GET", FIREBASE_USER_URL.format(username=u)
                        )
                        if not isinstance(raw, dict):
                            rec = {"username": u, "missing": True}
                        else:
                            about = raw.get("about") or ""
                            links = extract_links_from_text(about, is_html=True)
                            submitted = raw.get("submitted") or []
                            rec = {
                                "username": u,
                                "created": raw.get("created"),
                                "karma": raw.get("karma", 0),
                                "submitted_count": len(submitted),
                                "about": about,
                                "links": {
                                    "github": links.github,
                                    "bluesky": links.bluesky,
                                    "mastodon": links.mastodon,
                                    "twitter": links.twitter,
                                    "domains": links.domains,
                                },
                            }
                        async with write_lock:
                            f.write(orjson.dumps(rec) + b"\n")
                            stats["fetched"] += 1
                            if not rec.get("missing"):
                                if rec["about"]:
                                    stats["with_about"] += 1
                                lks = rec["links"]
                                if lks["github"]:
                                    stats["with_github"] += 1
                                if lks["bluesky"]:
                                    stats["with_bluesky"] += 1
                                if lks["mastodon"]:
                                    stats["with_mastodon"] += 1
                                if lks["twitter"]:
                                    stats["with_twitter"] += 1
                            if stats["fetched"] % 200 == 0:
                                f.flush()
                            pbar.update(1)
                            pbar.set_postfix(
                                {
                                    "gh": stats["with_github"],
                                    "bsky": stats["with_bluesky"],
                                    "masto": stats["with_mastodon"],
                                    "rps": f"{client.current_rps:.0f}",
                                }
                            )
                    except RateLimitError:
                        async with write_lock:
                            stats["errors"] += 1
                            pbar.update(1)
                    finally:
                        queue.task_done()

            workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
            await asyncio.gather(*workers)
            f.flush()
            pbar.close()

    return stats


def load_existing_hn_usernames(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = orjson.loads(line)
                u = obj.get("username")
                if u:
                    seen.add(u)
            except orjson.JSONDecodeError:
                continue
    return seen


async def run_hn_phase0(
    *,
    target_users: int = 10_000,
    out_jsonl: Path = Path("data/raw/hn_users.jsonl"),
    firebase_rps: float = 60.0,
    firebase_concurrency: int = 30,
) -> dict[str, int]:
    already_seen = load_existing_hn_usernames(out_jsonl)
    remaining = max(0, target_users - len(already_seen))
    print(f"HN Phase 0: {len(already_seen)} already fetched, need {remaining} more (target={target_users}).")
    if remaining == 0:
        return {"fetched": 0, "already_had": len(already_seen)}
    new_authors = await discover_active_hn_authors(remaining, already_seen=already_seen)
    return await fetch_hn_profiles_firebase(
        new_authors,
        out_jsonl,
        target_rps=firebase_rps,
        concurrency=firebase_concurrency,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 HN author discovery & Firebase bio scan")
    parser.add_argument("--target-users", type=int, default=10_000)
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/raw/hn_users.jsonl"))
    parser.add_argument("--firebase-rps", type=float, default=60.0)
    parser.add_argument("--firebase-concurrency", type=int, default=30)
    args = parser.parse_args()

    stats = asyncio.run(
        run_hn_phase0(
            target_users=args.target_users,
            out_jsonl=args.out_jsonl,
            firebase_rps=args.firebase_rps,
            firebase_concurrency=args.firebase_concurrency,
        )
    )
    print("HN Phase 0 stats:", stats)


if __name__ == "__main__":
    main()
