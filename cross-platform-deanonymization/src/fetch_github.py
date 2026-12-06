"""Phase 0 GitHub GraphQL v4 collector with alias batching and dynamic rate-limit pacing.

Batches 12 GitHub logins per single GraphQL request while reading `rateLimit { cost remaining resetAt }`
from every response to stay comfortably inside GitHub's 5,000 pts/hr primary limit and secondary
concurrency guard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import orjson
from tqdm import tqdm

from src.env import get_github_token
from src.links import extract_links_from_github_profile
from src.rate_limit import AdaptiveRateLimiter, RateLimitError

GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"


def _build_batch_query(logins: list[str]) -> tuple[str, dict[str, str]]:
    """Build an alias-batched GraphQL query for `len(logins)` users in one HTTP request."""
    var_decls = ", ".join(f"$u{i}: String!" for i in range(len(logins)))
    variables = {f"u{i}": login for i, login in enumerate(logins)}
    blocks = []
    for i in range(len(logins)):
        blocks.append(
            f"""
            u{i}: user(login: $u{i}) {{
              login
              name
              bio
              company
              location
              websiteUrl
              createdAt
              followers {{ totalCount }}
              socialAccounts(first: 10) {{
                nodes {{ provider url }}
              }}
              repositories(first: 10, privacy: PUBLIC, isFork: false, orderBy: {{field: PUSHED_AT, direction: DESC}}) {{
                totalCount
                nodes {{
                  name
                  description
                  primaryLanguage {{ name }}
                  stargazerCount
                }}
              }}
              issueComments(first: 1) {{
                totalCount
              }}
            }}
            """
        )
    query = f"""
    query({var_decls}) {{
      rateLimit {{
        cost
        remaining
        limit
        resetAt
      }}
      {''.join(blocks)}
    }}
    """
    return query, variables


def load_existing_github_logins(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = orjson.loads(line)
                q = obj.get("queried_login") or obj.get("login")
                if q:
                    seen.add(q.lower())
            except orjson.JSONDecodeError:
                continue
    return seen


def collect_github_logins_from_hn(hn_jsonl: Path, *, min_hn_submitted: int = 30) -> list[str]:
    """Extract unique GitHub logins from qualifying HN users (filtering out inactive HN accounts)."""
    seen: set[str] = set()
    logins: list[str] = []
    with hn_jsonl.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            obj = orjson.loads(line)
            if obj.get("missing"):
                continue
            if int(obj.get("submitted_count", 0)) < min_hn_submitted:
                continue
            for gh in obj.get("links", {}).get("github", []):
                low = gh.lower()
                if low not in seen:
                    seen.add(low)
                    logins.append(gh)
    return logins


async def fetch_github_profiles_graphql(
    logins: list[str],
    out_jsonl: Path,
    *,
    batch_size: int = 12,
    target_rps: float = 1.0,
    concurrency: int = 2,
) -> dict[str, int]:
    """Fetch GitHub profiles in alias-batched GraphQL calls with live `rateLimit` pacing."""
    token = get_github_token()
    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN not found in .env or ../.env. Please set GITHUB_TOKEN for GraphQL v4."
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    already_seen = load_existing_github_logins(out_jsonl)
    todo = [u for u in logins if u.lower() not in already_seen]
    print(f"GitHub Phase 0: {len(already_seen)} already fetched, {len(todo)} remaining (batch={batch_size}).")

    stats = {
        "fetched": 0,
        "found_users": 0,
        "missing_or_org": 0,
        "with_bluesky": 0,
        "with_mastodon": 0,
        "with_twitter": 0,
        "errors": 0,
    }
    if not todo:
        return stats

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]

    async with AdaptiveRateLimiter(
        name="github_graphql",
        target_rps=target_rps,
        concurrency=concurrency,
        reserve_buffer=80,
        headers={"Authorization": f"Bearer {token}"},
        http2=True,
    ) as client:
        with out_jsonl.open("ab") as f:
            pbar = tqdm(total=len(todo), desc="GitHub GraphQL users")

            async def process_batch(batch: list[str]) -> list[dict]:
                query, variables = _build_batch_query(batch)
                payload = await client.request_json(
                    "POST",
                    GITHUB_GRAPHQL_URL,
                    json_body={"query": query, "variables": variables},
                    allow_404=False,
                )
                data = (payload or {}).get("data") or {}
                client.update_from_graphql_ratelimit(data.get("rateLimit"))

                out_rows: list[dict] = []
                for idx, queried_login in enumerate(batch):
                    u_obj = data.get(f"u{idx}")
                    if not isinstance(u_obj, dict):
                        out_rows.append({"queried_login": queried_login, "missing": True})
                        continue
                    social_nodes = (u_obj.get("socialAccounts") or {}).get("nodes") or []
                    repos_obj = u_obj.get("repositories") or {}
                    repo_nodes = repos_obj.get("nodes") or []
                    rec_for_links = {
                        "bio": u_obj.get("bio") or "",
                        "websiteUrl": u_obj.get("websiteUrl") or "",
                        "socialAccounts": social_nodes,
                    }
                    links = extract_links_from_github_profile(rec_for_links)
                    described_repos = sum(
                        1 for r in repo_nodes if (r.get("description") or "").strip()
                    )
                    out_rows.append(
                        {
                            "queried_login": queried_login,
                            "login": u_obj.get("login"),
                            "name": u_obj.get("name"),
                            "bio": u_obj.get("bio") or "",
                            "company": u_obj.get("company") or "",
                            "location": u_obj.get("location") or "",
                            "websiteUrl": u_obj.get("websiteUrl") or "",
                            "createdAt": u_obj.get("createdAt"),
                            "followers": (u_obj.get("followers") or {}).get("totalCount", 0),
                            "repo_total": repos_obj.get("totalCount", 0),
                            "described_repos_top10": described_repos,
                            "issue_comment_total": (u_obj.get("issueComments") or {}).get(
                                "totalCount", 0
                            ),
                            "socialAccounts": social_nodes,
                            "repos_sample": repo_nodes,
                            "links": {
                                "bluesky": links.bluesky,
                                "mastodon": links.mastodon,
                                "twitter": links.twitter,
                                "domains": links.domains,
                            },
                        }
                    )
                return out_rows

            # Process batches with bounded concurrency to respect GitHub secondary rate limits
            sem = asyncio.Semaphore(concurrency)
            write_lock = asyncio.Lock()

            async def run_one(batch: list[str]) -> None:
                async with sem:
                    try:
                        rows = await process_batch(batch)
                    except RateLimitError:
                        async with write_lock:
                            stats["errors"] += len(batch)
                            pbar.update(len(batch))
                        return
                    async with write_lock:
                        for r in rows:
                            f.write(orjson.dumps(r) + b"\n")
                            stats["fetched"] += 1
                            if r.get("missing"):
                                stats["missing_or_org"] += 1
                            else:
                                stats["found_users"] += 1
                                lks = r["links"]
                                if lks["bluesky"]:
                                    stats["with_bluesky"] += 1
                                if lks["mastodon"]:
                                    stats["with_mastodon"] += 1
                                if lks["twitter"]:
                                    stats["with_twitter"] += 1
                        f.flush()
                        pbar.update(len(rows))
                        pbar.set_postfix(
                            {
                                "ok": stats["found_users"],
                                "bsky": stats["with_bluesky"],
                                "masto": stats["with_mastodon"],
                                "rem": client.last_remaining,
                            }
                        )

            await asyncio.gather(*(run_one(b) for b in batches))
            pbar.close()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 GitHub GraphQL batched profile fetcher")
    parser.add_argument("--hn-jsonl", type=Path, default=Path("data/raw/hn_users.jsonl"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/raw/github_users.jsonl"))
    parser.add_argument("--min-hn-submitted", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--rps", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    logins = collect_github_logins_from_hn(args.hn_jsonl, min_hn_submitted=args.min_hn_submitted)
    stats = asyncio.run(
        fetch_github_profiles_graphql(
            logins,
            args.out_jsonl,
            batch_size=args.batch_size,
            target_rps=args.rps,
            concurrency=args.concurrency,
        )
    )
    print("GitHub Phase 0 stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
