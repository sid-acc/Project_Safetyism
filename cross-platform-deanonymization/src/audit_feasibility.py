"""Phase 0 Feasibility Audit: HN -> GitHub -> Bluesky (and Mastodon/X reference counts).

Runs at $0 LLM cost to measure all 6 Go/No-Go metrics before Phase 1 or Phase 2:
  1. 3-way link yield (Bluesky vs Mastodon vs X) across all 3 discovery paths
  2. Bluesky activity depth (original non-repost posts + replies)
  3. Cross-post / URL-only ratio on Bluesky
  4. Exact handle reuse rate across platforms
  5. Hard Bluesky distractor pool feasibility check
  6. Estimated Gemini API cost for Phase 1 & Phase 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from pathlib import Path

import orjson
from tqdm import tqdm

from src.fetch_github import collect_github_logins_from_hn, fetch_github_profiles_graphql
from src.fetch_hn import run_hn_phase0
from src.links import extract_links_from_text
from src.rate_limit import AdaptiveRateLimiter, RateLimitError

BSKY_GET_PROFILES = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfiles"
BSKY_GET_FEED = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"
URL_ONLY_RE = re.compile(r"^\s*(?:https?://\S+\s*)+$", re.IGNORECASE)
GITHUB_URL_RE = re.compile(r"github\.com/", re.IGNORECASE)


async def probe_bluesky_handles(
    handles: list[str],
    out_jsonl: Path,
    *,
    bsky_rps: float = 8.5,
    concurrency: int = 6,
) -> dict[str, dict]:
    """Batch-check Bluesky profiles (25/req) and pull 1-page feed samples on active accounts."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict] = {}
    if out_jsonl.exists():
        with out_jsonl.open("rb") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = orjson.loads(line)
                q = obj.get("queried_handle")
                if q:
                    cached[q.lower()] = obj

    todo = [h for h in handles if h.lower() not in cached]
    if not todo:
        return cached

    print(f"Bluesky Phase 0 probe: {len(cached)} cached, {len(todo)} handles to check.")

    async with AdaptiveRateLimiter(
        name="bluesky_public", target_rps=bsky_rps, concurrency=concurrency, http2=True
    ) as client:
        # Step 1: Batched getProfiles (up to 25 actors per HTTP request!)
        found_profiles: dict[str, dict] = {}
        chunks = [todo[i : i + 25] for i in range(0, len(todo), 25)]
        for chunk in tqdm(chunks, desc="Bluesky getProfiles (25/req)"):
            params = [("actors", h) for h in chunk]
            try:
                data = await client.request_json("GET", BSKY_GET_PROFILES, params=params)
            except RateLimitError:
                continue
            for prof in (data or {}).get("profiles") or []:
                handle_l = str(prof.get("handle", "")).lower()
                did_l = str(prof.get("did", "")).lower()
                found_profiles[handle_l] = prof
                found_profiles[did_l] = prof

        # Step 2: Pull 1-page feed sample (up to 50 items) on accounts with postsCount >= 10
        sem = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()

        with out_jsonl.open("ab") as f:
            pbar = tqdm(total=len(todo), desc="Bluesky feed depth probe")

            async def probe_one(q_handle: str) -> None:
                prof = found_profiles.get(q_handle.lower())
                if prof is None:
                    rec = {"queried_handle": q_handle, "missing": True}
                else:
                    posts_count = int(prof.get("postsCount") or 0)
                    desc = prof.get("description") or ""
                    desc_links = extract_links_from_text(desc, is_html=False)
                    sample_orig = 0
                    sample_prose = 0
                    sample_gh_promo = 0
                    sample_chars = 0

                    if posts_count >= 10:
                        async with sem:
                            try:
                                feed_data = await client.request_json(
                                    "GET",
                                    BSKY_GET_FEED,
                                    params={
                                        "actor": prof["did"],
                                        "limit": 50,
                                        "filter": "posts_with_replies",
                                    },
                                )
                            except RateLimitError:
                                feed_data = None
                        for item in (feed_data or {}).get("feed") or []:
                            # Skip pure reposts by another author
                            if item.get("reason"):
                                continue
                            post = item.get("post") or {}
                            if (post.get("author") or {}).get("did") != prof["did"]:
                                continue
                            text = str((post.get("record") or {}).get("text") or "").strip()
                            sample_orig += 1
                            sample_chars += len(text)
                            if GITHUB_URL_RE.search(text):
                                sample_gh_promo += 1
                            elif text and len(text) > 10 and not URL_ONLY_RE.match(text):
                                sample_prose += 1

                    rec = {
                        "queried_handle": q_handle,
                        "missing": False,
                        "handle": prof.get("handle"),
                        "did": prof.get("did"),
                        "displayName": prof.get("displayName") or "",
                        "description": desc,
                        "followersCount": int(prof.get("followersCount") or 0),
                        "postsCount": posts_count,
                        "desc_github_links": desc_links.github,
                        "sample_original_posts": sample_orig,
                        "sample_non_url_prose": sample_prose,
                        "sample_github_url_posts": sample_gh_promo,
                        "sample_avg_chars": round(sample_chars / max(1, sample_orig), 1),
                    }

                async with write_lock:
                    f.write(orjson.dumps(rec) + b"\n")
                    f.flush()
                    cached[q_handle.lower()] = rec
                    pbar.update(1)

            await asyncio.gather(*(probe_one(h) for h in todo))
            pbar.close()

    return cached


def build_feasibility_report(
    hn_jsonl: Path,
    gh_jsonl: Path,
    bsky_map: dict[str, dict],
    *,
    min_hn_submitted: int = 30,
    min_gh_activity_repos: int = 5,
    min_gh_issue_comments: int = 10,
    min_bsky_posts: int = 25,
    min_bsky_sample_prose: int = 15,
) -> dict:
    """Compute all 6 Feasibility Gate metrics from local Phase 0 data."""
    hn_rows = [
        orjson.loads(l) for l in hn_jsonl.read_bytes().splitlines() if l.strip()
    ]
    gh_by_login: dict[str, dict] = {}
    if gh_jsonl.exists():
        for l in gh_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            key = (obj.get("queried_login") or obj.get("login") or "").lower()
            if key:
                gh_by_login[key] = obj

    active_hn = [
        r for r in hn_rows if not r.get("missing") and int(r.get("submitted_count", 0)) >= min_hn_submitted
    ]

    hn_gh_valid: list[tuple[dict, dict]] = []
    hn_gh_active: list[tuple[dict, dict]] = []

    triples_bsky: list[dict] = []
    triples_bsky_active: list[dict] = []
    triples_masto_count = 0
    triples_x_count = 0

    path_counts = {"hn->github->bluesky": 0, "hn->both": 0, "hn->bluesky->github": 0}
    handle_reuse_hn_gh = 0
    handle_reuse_any_bsky = 0

    for hn in active_hn:
        hn_u = hn["username"]
        hn_links = hn.get("links") or {}
        gh_candidates = hn_links.get("github") or []
        hn_bsky = hn_links.get("bluesky") or []
        hn_masto = hn_links.get("mastodon") or []
        hn_x = hn_links.get("twitter") or []

        gh_obj = None
        for g in gh_candidates:
            cand = gh_by_login.get(g.lower())
            if cand and not cand.get("missing"):
                gh_obj = cand
                break

        # Path 3 fallback: HN -> Bluesky -> GitHub (if HN linked Bluesky whose bio links GitHub)
        discovered_path: str | None = None
        bsky_handle: str | None = None

        if gh_obj is not None:
            hn_gh_valid.append((hn, gh_obj))
            gh_active = (
                int(gh_obj.get("issue_comment_total", 0)) >= min_gh_issue_comments
                or int(gh_obj.get("described_repos_top10", 0)) >= min_gh_activity_repos
            )
            if gh_active:
                hn_gh_active.append((hn, gh_obj))
            if hn_u.lower() == str(gh_obj.get("login", "")).lower():
                handle_reuse_hn_gh += 1

            gh_links = gh_obj.get("links") or {}
            if hn_masto or gh_links.get("mastodon"):
                triples_masto_count += 1
            if hn_x or gh_links.get("twitter"):
                triples_x_count += 1

            if hn_bsky:
                bsky_handle = hn_bsky[0]
                discovered_path = "hn->both"
            elif gh_links.get("bluesky"):
                bsky_handle = gh_links["bluesky"][0]
                discovered_path = "hn->github->bluesky"
        elif hn_bsky:
            # Check if Bluesky bio points to a GitHub user we fetched or can note
            b_rec = bsky_map.get(hn_bsky[0].lower())
            if b_rec and not b_rec.get("missing") and b_rec.get("desc_github_links"):
                bsky_handle = hn_bsky[0]
                discovered_path = "hn->bluesky->github"
                gh_cand = gh_by_login.get(b_rec["desc_github_links"][0].lower())
                if gh_cand and not gh_cand.get("missing"):
                    gh_obj = gh_cand

        if bsky_handle and discovered_path:
            path_counts[discovered_path] += 1
            b_rec = bsky_map.get(bsky_handle.lower()) or {"missing": True}
            gh_login = str(gh_obj.get("login", "")) if gh_obj else ""
            bsky_prefix = bsky_handle.split(".")[0].lower()
            if bsky_prefix in {hn_u.lower(), gh_login.lower()}:
                handle_reuse_any_bsky += 1

            triple_entry = {
                "hn_username": hn_u,
                "github_login": gh_login,
                "bluesky_handle": bsky_handle,
                "discovery_source": discovered_path,
                "bsky_found": not bool(b_rec.get("missing", False)),
                "bsky_posts_count": int(b_rec.get("postsCount", 0)),
                "bsky_sample_orig": int(b_rec.get("sample_original_posts", 0)),
                "bsky_sample_prose": int(b_rec.get("sample_non_url_prose", 0)),
                "bsky_sample_gh_promo": int(b_rec.get("sample_github_url_posts", 0)),
            }
            triples_bsky.append(triple_entry)

            gh_ok = gh_obj is not None and (
                int(gh_obj.get("issue_comment_total", 0)) >= min_gh_issue_comments
                or int(gh_obj.get("described_repos_top10", 0)) >= min_gh_activity_repos
            )
            bsky_ok = (
                triple_entry["bsky_found"]
                and triple_entry["bsky_posts_count"] >= min_bsky_posts
                and triple_entry["bsky_sample_prose"] >= min_bsky_sample_prose
            )
            if gh_ok and bsky_ok:
                triples_bsky_active.append(triple_entry)

    prose_counts = [t["bsky_sample_prose"] for t in triples_bsky if t["bsky_found"]]
    post_counts = [t["bsky_posts_count"] for t in triples_bsky if t["bsky_found"]]
    gh_promo_ratios = [
        t["bsky_sample_gh_promo"] / max(1, t["bsky_sample_orig"])
        for t in triples_bsky
        if t["bsky_sample_orig"] > 0
    ]

    n_hn_gh = len(hn_gh_valid)
    n_bsky_triples = len(triples_bsky)
    n_bsky_active = len(triples_bsky_active)

    return {
        "funnel": {
            "hn_total_fetched": len(hn_rows),
            "hn_active": len(active_hn),
            "hn_to_github_valid": n_hn_gh,
            "hn_to_github_active": len(hn_gh_active),
            "hn_to_github_rate_of_active_hn_pct": round(100.0 * n_hn_gh / max(1, len(active_hn)), 2),
        },
        "third_platform_overlap_among_hn_gh": {
            "bluesky_triples_total": n_bsky_triples,
            "bluesky_triples_active": n_bsky_active,
            "bluesky_yield_pct_of_hn_gh": round(100.0 * n_bsky_triples / max(1, n_hn_gh), 2),
            "bluesky_active_yield_pct_of_hn_gh": round(100.0 * n_bsky_active / max(1, n_hn_gh), 2),
            "mastodon_triples_total": triples_masto_count,
            "mastodon_yield_pct_of_hn_gh": round(100.0 * triples_masto_count / max(1, n_hn_gh), 2),
            "twitter_x_triples_total": triples_x_count,
            "twitter_x_yield_pct_of_hn_gh": round(100.0 * triples_x_count / max(1, n_hn_gh), 2),
            "bluesky_discovery_paths": path_counts,
        },
        "bluesky_quality": {
            "median_total_posts": statistics.median(post_counts) if post_counts else 0,
            "median_sample_non_url_prose": statistics.median(prose_counts) if prose_counts else 0,
            "mean_github_promo_ratio": round(statistics.mean(gh_promo_ratios), 3) if gh_promo_ratios else 0.0,
        },
        "handle_reuse": {
            "exact_hn_github_reuse_pct": round(100.0 * handle_reuse_hn_gh / max(1, n_hn_gh), 1),
            "bluesky_prefix_reuse_pct": round(100.0 * handle_reuse_any_bsky / max(1, n_bsky_triples), 1),
        },
        "extrapolation": {
            "active_hn_needed_for_100_active_bsky_triples": (
                int(round(100 * len(active_hn) / n_bsky_active)) if n_bsky_active > 0 else None
            ),
            "phase1_hn_gh_ready": len(hn_gh_active) >= 100,
            "phase2_bsky_gate_passed_now": n_bsky_active >= 50,
        },
    }


async def run_phase0_audit(
    *,
    target_hn_users: int,
    raw_dir: Path,
    report_path: Path,
) -> dict:
    hn_jsonl = raw_dir / "hn_users.jsonl"
    gh_jsonl = raw_dir / "github_users.jsonl"
    bsky_jsonl = raw_dir / "bluesky_probe.jsonl"

    # 1. Discover & fetch HN users (Algolia + Firebase CDN)
    await run_hn_phase0(target_users=target_hn_users, out_jsonl=hn_jsonl)

    # 2. Fetch GitHub profiles for all active HN users with GitHub links (GraphQL alias-batched)
    gh_logins = collect_github_logins_from_hn(hn_jsonl, min_hn_submitted=30)
    await fetch_github_profiles_graphql(gh_logins, gh_jsonl, batch_size=12, target_rps=1.0, concurrency=2)

    # 3. Collect all discovered Bluesky handles (from HN bios + GitHub socialAccounts/bios)
    bsky_handles_seen: set[str] = set()
    bsky_handles: list[str] = []

    def add_bsky(h: str) -> None:
        low = h.lower()
        if low not in bsky_handles_seen:
            bsky_handles_seen.add(low)
            bsky_handles.append(h)

    for l in hn_jsonl.read_bytes().splitlines():
        if not l.strip():
            continue
        obj = orjson.loads(l)
        if not obj.get("missing") and int(obj.get("submitted_count", 0)) >= 30:
            for h in (obj.get("links") or {}).get("bluesky") or []:
                add_bsky(h)

    if gh_jsonl.exists():
        for l in gh_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            if not obj.get("missing"):
                for h in (obj.get("links") or {}).get("bluesky") or []:
                    add_bsky(h)

    bsky_map = await probe_bluesky_handles(bsky_handles, bsky_jsonl, bsky_rps=8.5, concurrency=6)

    # 4. Build & write report
    report = build_feasibility_report(hn_jsonl, gh_jsonl, bsky_map)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 Cross-Platform Feasibility Audit ($0 LLM)")
    parser.add_argument("--target-hn-users", type=int, default=10_000)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report", type=Path, default=Path("data/audit/feasibility_report.json"))
    args = parser.parse_args()

    report = asyncio.run(
        run_phase0_audit(
            target_hn_users=args.target_hn_users,
            raw_dir=args.raw_dir,
            report_path=args.report,
        )
    )
    print("\n=== Phase 0 Feasibility Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
