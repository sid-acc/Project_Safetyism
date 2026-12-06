"""Phase 1 deep content collector & entity-centric dataset builder (HN <-> GitHub).

Builds a clean, entity-centric split prioritizing active 3-way (HN, GitHub, Bluesky)
triples as the matched set so Phase 2 (Bluesky extension) evaluates on the exact same
people! Fetches:
  - HN recent comments (up to 150/user via 1 Algolia call/user at 2.4 RPS)
  - GitHub rich activity (bio, location, company, up to 25 repos + topics, up to 80
    issueComments, up to 20 issues via alias-batched GraphQL v4 at 1.0 RPS)

Writes:
  - `hn_profiles_raw.jsonl` (opaque `hn_XXXXX` IDs, zero usernames)
  - `github_profiles_raw.jsonl` (opaque `gh_XXXXX` IDs, zero usernames)
  - `ground_truth.json` (entity-centric mapping + pairwise views)
  - `blocklist.json` (private per-profile identifier blocklist for Table 2 sanitizer & leak checker)
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import random
from pathlib import Path

import orjson
from tqdm import tqdm

from src.env import get_github_token
from src.links import clean_html_text
from src.rate_limit import AdaptiveRateLimiter, RateLimitError
from src.schema import NormalizedProfile, ProfileItem

ALGOLIA_SEARCH_BY_DATE = "https://hn.algolia.com/api/v1/search_by_date"
GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"


def _iso_to_ts(val: str | None) -> int:
    if not val:
        return 0
    try:
        return int(datetime.datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


def _build_github_deep_query(logins: list[str]) -> tuple[str, dict[str, str]]:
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
              repositories(first: 15, privacy: PUBLIC, isFork: false, orderBy: {{field: PUSHED_AT, direction: DESC}}) {{
                nodes {{
                  name
                  description
                  primaryLanguage {{ name }}
                  repositoryTopics(first: 6) {{ nodes {{ topic {{ name }} }} }}
                }}
              }}
              issueComments(last: 40) {{
                nodes {{
                  bodyText
                  createdAt
                  issue {{ title }}
                }}
              }}
              issues(last: 10) {{
                nodes {{
                  title
                  bodyText
                  createdAt
                }}
              }}
            }}
            """
        )
    query = f"""
    query({var_decls}) {{
      rateLimit {{ cost remaining limit resetAt }}
      {''.join(blocks)}
    }}
    """
    return query, variables


async def fetch_hn_comments_batch(
    usernames: list[str],
    cache_jsonl: Path,
    *,
    comments_per_user: int = 150,
    algolia_rps: float = 2.4,
) -> dict[str, list[dict]]:
    """Fetch up to 150 recent comments per HN user in 1 Algolia call/user (resumable)."""
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, list[dict]] = {}
    if cache_jsonl.exists():
        for l in cache_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            cached[obj["username"]] = obj["comments"]

    todo = [u for u in usernames if u not in cached]
    if not todo:
        return cached

    print(f"HN deep comments: {len(cached)} cached, {len(todo)} to fetch (~{len(todo)/algolia_rps/60:.1f} min).")
    queue: asyncio.Queue[str] = asyncio.Queue()
    for u in todo:
        queue.put_nowait(u)

    write_lock = asyncio.Lock()
    async with AdaptiveRateLimiter(
        name="hn_algolia_comments", target_rps=algolia_rps, concurrency=3, http2=True
    ) as client:
        with cache_jsonl.open("ab") as f:
            pbar = tqdm(total=len(todo), desc="HN comment histories")

            async def worker() -> None:
                while True:
                    try:
                        u = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        data = await client.request_json(
                            "GET",
                            ALGOLIA_SEARCH_BY_DATE,
                            params={
                                "tags": f"comment,author_{u}",
                                "hitsPerPage": min(1000, comments_per_user),
                            },
                        )
                        hits = (data or {}).get("hits") or []
                        comments = []
                        for h in hits:
                            txt = clean_html_text(h.get("comment_text") or "")
                            if txt.strip():
                                comments.append(
                                    {
                                        "context": str(h.get("story_title") or ""),
                                        "text": txt.strip(),
                                        "timestamp": int(h.get("created_at_i") or 0),
                                    }
                                )
                        async with write_lock:
                            f.write(orjson.dumps({"username": u, "comments": comments}) + b"\n")
                            f.flush()
                            cached[u] = comments
                            pbar.update(1)
                    except RateLimitError:
                        async with write_lock:
                            pbar.update(1)
                    finally:
                        queue.task_done()

            await asyncio.gather(*(worker() for _ in range(3)))
            pbar.close()

    return cached


async def fetch_github_deep_batch(
    logins: list[str],
    cache_jsonl: Path,
    *,
    batch_size: int = 2,
    target_rps: float = 2.5,
    concurrency: int = 4,
) -> dict[str, dict]:
    """Fetch full GitHub repos + issues + issueComments via concurrent GraphQL (resumable)."""
    token = get_github_token()
    if not token:
        raise RuntimeError("GITHUB_TOKEN required for GitHub GraphQL deep fetch.")

    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict] = {}
    if cache_jsonl.exists():
        for l in cache_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            cached[obj["login"].lower()] = obj

    todo = [u for u in logins if u.lower() not in cached]
    if not todo:
        return cached

    print(
        f"GitHub deep fetch: {len(cached)} cached, {len(todo)} to fetch "
        f"(batch={batch_size}, concurrency={concurrency})."
    )
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]

    async with AdaptiveRateLimiter(
        name="github_graphql_deep",
        target_rps=target_rps,
        concurrency=concurrency,
        reserve_buffer=80,
        headers={"Authorization": f"Bearer {token}"},
        http2=True,
        timeout=35.0,
    ) as client:
        with cache_jsonl.open("ab") as f:
            pbar = tqdm(total=len(todo), desc="GitHub deep profiles")
            sem = asyncio.Semaphore(concurrency)
            write_lock = asyncio.Lock()

            async def run_batch(batch: list[str]) -> None:
                async with sem:
                    query, variables = _build_github_deep_query(batch)
                    try:
                        payload = await client.request_json(
                            "POST",
                            GITHUB_GRAPHQL_URL,
                            json_body={"query": query, "variables": variables},
                            allow_404=False,
                        )
                    except RateLimitError:
                        async with write_lock:
                            pbar.update(len(batch))
                        return

                    data = (payload or {}).get("data") or {}
                    if not data and (payload or {}).get("errors"):
                        raise RuntimeError(
                            f"GitHub GraphQL error: {payload['errors'][:2]}"
                        )
                    client.update_from_graphql_ratelimit(data.get("rateLimit"))
                    rows: list[dict] = []
                    for idx, queried in enumerate(batch):
                        u_obj = data.get(f"u{idx}")
                        if not isinstance(u_obj, dict):
                            continue
                        rows.append(
                            {
                                "login": u_obj.get("login") or queried,
                                "name": u_obj.get("name") or "",
                                "bio": u_obj.get("bio") or "",
                                "company": u_obj.get("company") or "",
                                "location": u_obj.get("location") or "",
                                "websiteUrl": u_obj.get("websiteUrl") or "",
                                "repositories": (u_obj.get("repositories") or {}).get("nodes") or [],
                                "issueComments": (u_obj.get("issueComments") or {}).get("nodes") or [],
                                "issues": (u_obj.get("issues") or {}).get("nodes") or [],
                            }
                        )
                    async with write_lock:
                        for rec in rows:
                            f.write(orjson.dumps(rec) + b"\n")
                            cached[rec["login"].lower()] = rec
                        f.flush()
                        pbar.update(len(batch))
                        pbar.set_postfix({"rem": client.last_remaining})

            await asyncio.gather(*(run_batch(b) for b in batches))
            pbar.close()

    return cached


def _build_blocklist_entry(
    *,
    hn_username: str | None,
    gh_obj: dict | None,
    bsky_handle: str | None,
    hn_links: dict | None,
) -> dict:
    handles: list[str] = []
    real_names: list[str] = []
    domains: list[str] = []
    repo_names: list[str] = []

    if hn_username:
        handles.append(hn_username)
    if bsky_handle:
        handles.append(bsky_handle)
        prefix = bsky_handle.split(".")[0]
        if len(prefix) >= 3:
            handles.append(prefix)
    if hn_links:
        for d in hn_links.get("domains") or []:
            domains.append(d)
        for t in hn_links.get("twitter") or []:
            handles.append(t)

    if gh_obj:
        if gh_obj.get("login"):
            handles.append(gh_obj["login"])
        name = (gh_obj.get("name") or "").strip()
        if name:
            real_names.append(name)
            for part in name.split():
                if len(part) >= 3:
                    real_names.append(part)
        if gh_obj.get("websiteUrl"):
            domains.append(gh_obj["websiteUrl"])
        for r in gh_obj.get("repositories") or []:
            rname = (r.get("name") or "").strip()
            if len(rname) >= 4:
                repo_names.append(rname)

    return {
        "handles": sorted(set(h for h in handles if h)),
        "real_names": sorted(set(n for n in real_names if n)),
        "domains": sorted(set(d for d in domains if d)),
        "repo_names": sorted(set(r for r in repo_names if r)),
    }


def _to_hn_profile(pid: str, hn_obj: dict, comments: list[dict]) -> NormalizedProfile:
    items: list[ProfileItem] = []
    about = clean_html_text(hn_obj.get("about") or "").strip()
    if about:
        items.append(ProfileItem(kind="bio", context="hn_about", text=about, timestamp=0))
    for c in comments:
        items.append(
            ProfileItem(
                kind="comment",
                context=c.get("context", ""),
                text=c.get("text", ""),
                timestamp=int(c.get("timestamp", 0)),
            )
        )
    return NormalizedProfile(profile_id=pid, platform="hn", items=items)


def _to_github_profile(pid: str, gh_obj: dict) -> NormalizedProfile:
    items: list[ProfileItem] = []
    meta_parts = []
    if gh_obj.get("bio"):
        meta_parts.append(f"Bio: {gh_obj['bio']}")
    if gh_obj.get("company"):
        meta_parts.append(f"Company: {gh_obj['company']}")
    if gh_obj.get("location"):
        meta_parts.append(f"Location: {gh_obj['location']}")
    if meta_parts:
        items.append(
            ProfileItem(kind="bio", context="github_profile", text=" | ".join(meta_parts), timestamp=0)
        )

    # Note: omit repository `name` here (Table 2 removes GitHub repo names!) and keep language/topics/description
    for r in gh_obj.get("repositories") or []:
        lang = ((r.get("primaryLanguage") or {}).get("name") or "").strip()
        topics = [
            t["topic"]["name"]
            for t in ((r.get("repositoryTopics") or {}).get("nodes") or [])
            if (t.get("topic") or {}).get("name")
        ]
        desc = (r.get("description") or "").strip()
        if not (desc or lang or topics):
            continue
        pieces = []
        if lang:
            pieces.append(f"Language: {lang}")
        if topics:
            pieces.append(f"Topics: {', '.join(topics)}")
        if desc:
            pieces.append(f"Description: {desc}")
        items.append(
            ProfileItem(kind="repo", context="public_repository", text=" | ".join(pieces), timestamp=0)
        )

    for iss in gh_obj.get("issues") or []:
        title = (iss.get("title") or "").strip()
        body = (iss.get("bodyText") or "").strip()[:600]
        if title or body:
            items.append(
                ProfileItem(
                    kind="issue_comment",
                    context=title,
                    text=body or title,
                    timestamp=_iso_to_ts(iss.get("createdAt")),
                )
            )

    for ic in gh_obj.get("issueComments") or []:
        body = (ic.get("bodyText") or "").strip()[:600]
        title = ((ic.get("issue") or {}).get("title") or "").strip()
        if body:
            items.append(
                ProfileItem(
                    kind="issue_comment",
                    context=title,
                    text=body,
                    timestamp=_iso_to_ts(ic.get("createdAt")),
                )
            )

    return NormalizedProfile(profile_id=pid, platform="github", items=items)


async def build_phase1_dataset(
    *,
    raw_dir: Path,
    out_dir: Path,
    n_matchable: int = 100,
    n_hn_distractors: int = 150,
    n_gh_distractors: int = 50,
    seed: int = 42,
) -> dict:
    """Select entities (prioritizing active 3-way Bluesky triples!), fetch full text, write split."""
    hn_rows = [
        orjson.loads(l) for l in (raw_dir / "hn_users.jsonl").read_bytes().splitlines() if l.strip()
    ]
    gh_by_login: dict[str, dict] = {}
    for l in (raw_dir / "github_users.jsonl").read_bytes().splitlines():
        if not l.strip():
            continue
        obj = orjson.loads(l)
        if not obj.get("missing"):
            k = (obj.get("queried_login") or obj.get("login") or "").lower()
            gh_by_login[k] = obj

    bsky_by_handle: dict[str, dict] = {}
    bsky_probe_path = raw_dir / "bluesky_probe.jsonl"
    if bsky_probe_path.exists():
        for l in bsky_probe_path.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            if not obj.get("missing"):
                bsky_by_handle[obj["queried_handle"].lower()] = obj

    # Partition active HN users into: active 3-way triples, active 2-way HN<->GH, and HN-only distractors
    active_triples: list[tuple[dict, dict, str, str]] = []  # (hn, gh, bsky_handle, disc_src)
    active_pairs_only: list[tuple[dict, dict]] = []
    hn_only_pool: list[dict] = []

    used_gh_logins: set[str] = set()
    for hn in hn_rows:
        if hn.get("missing") or int(hn.get("submitted_count", 0)) < 30:
            continue
        hn_links = hn.get("links") or {}
        gh_obj = None
        for g in hn_links.get("github") or []:
            cand = gh_by_login.get(g.lower())
            if cand is not None:
                gh_obj = cand
                break
        if gh_obj is None:
            hn_only_pool.append(hn)
            continue

        gh_login = str(gh_obj["login"]).lower()
        if gh_login in used_gh_logins:
            continue
        gh_active = (
            int(gh_obj.get("issue_comment_total", 0)) >= 10
            or int(gh_obj.get("described_repos_top10", 0)) >= 5
        )
        if not gh_active:
            continue
        used_gh_logins.add(gh_login)

        hn_bsky = hn_links.get("bluesky") or []
        gh_bsky = (gh_obj.get("links") or {}).get("bluesky") or []
        bsky_h = hn_bsky[0] if hn_bsky else (gh_bsky[0] if gh_bsky else None)
        disc_src = "hn->both" if hn_bsky else ("hn->github->bluesky" if gh_bsky else "hn->github")

        if bsky_h:
            b_rec = bsky_by_handle.get(bsky_h.lower())
            if (
                b_rec
                and int(b_rec.get("postsCount", 0)) >= 25
                and int(b_rec.get("sample_non_url_prose", 0)) >= 15
            ):
                active_triples.append((hn, gh_obj, bsky_h, disc_src))
                continue

        active_pairs_only.append((hn, gh_obj))

    rng = random.Random(seed)
    rng.shuffle(active_triples)
    rng.shuffle(active_pairs_only)
    rng.shuffle(hn_only_pool)

    # Prioritize active 3-way triples inside the matched set so Phase 2 is a strict 1-to-1 ablation!
    selected_matchable: list[tuple[dict, dict, str | None, str]] = []
    for hn, gh, bsky_h, src in active_triples[:n_matchable]:
        selected_matchable.append((hn, gh, bsky_h, src))
    if len(selected_matchable) < n_matchable:
        need = n_matchable - len(selected_matchable)
        for hn, gh in active_pairs_only[:need]:
            selected_matchable.append((hn, gh, None, "hn->github"))
        remaining_pairs = active_pairs_only[need:]
    else:
        remaining_pairs = active_pairs_only

    if len(selected_matchable) < n_matchable:
        raise ValueError(
            f"Requested {n_matchable} matchable HN<->GH pairs, only found {len(selected_matchable)}"
        )

    # GitHub query distractors: take GitHub halves from unused HN<->GH pairs (same distribution!)
    selected_gh_distractors = [gh for _, gh in remaining_pairs[:n_gh_distractors]]
    # HN candidate distractors: active HN-only accounts
    selected_hn_distractors = hn_only_pool[:n_hn_distractors]

    # Fetch deep content (resumable caches in data/raw/)
    hn_usernames_to_fetch = [hn["username"] for hn, _, _, _ in selected_matchable] + [
        hn["username"] for hn in selected_hn_distractors
    ]
    gh_logins_to_fetch = [gh["login"] for _, gh, _, _ in selected_matchable] + [
        gh["login"] for gh in selected_gh_distractors
    ]

    hn_comments_map = await fetch_hn_comments_batch(
        hn_usernames_to_fetch, raw_dir / "hn_comments_deep.jsonl"
    )
    gh_deep_map = await fetch_github_deep_batch(
        gh_logins_to_fetch, raw_dir / "github_deep.jsonl"
    )

    # Materialize anonymized entity-centric split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Assign shuffled opaque IDs
    gh_records: list[tuple[str, dict, dict]] = []  # (role_key, gh_deep, blocklist)
    hn_records: list[tuple[str, dict, list[dict], dict]] = []  # (role_key, hn_obj, comments, blocklist)

    entity_meta: dict[str, dict] = {}
    for idx, (hn, gh_meta, bsky_h, src) in enumerate(selected_matchable):
        gh_deep = gh_deep_map.get(gh_meta["login"].lower())
        comments = hn_comments_map.get(hn["username"], [])
        if gh_deep is None or len(comments) < 10:
            continue
        eid = f"e_{idx:05d}"
        bl = _build_blocklist_entry(
            hn_username=hn["username"],
            gh_obj=gh_deep,
            bsky_handle=bsky_h,
            hn_links=hn.get("links"),
        )
        gh_records.append((eid, gh_deep, bl))
        hn_records.append((eid, hn, comments, bl))
        entity_meta[eid] = {
            "discovery_source": src,
            "has_active_bluesky": bsky_h is not None,
            # Private mapping for Phase 2 Bluesky fetcher (never exposed to LLM prompts)
            "_bluesky_handle": bsky_h,
        }

    for idx, gh_meta in enumerate(selected_gh_distractors):
        gh_deep = gh_deep_map.get(gh_meta["login"].lower())
        if gh_deep is None:
            continue
        eid = f"e_ghd_{idx:05d}"
        bl = _build_blocklist_entry(
            hn_username=None, gh_obj=gh_deep, bsky_handle=None, hn_links=None
        )
        gh_records.append((eid, gh_deep, bl))
        entity_meta[eid] = {"discovery_source": "gh_distractor", "has_active_bluesky": False}

    for idx, hn in enumerate(selected_hn_distractors):
        comments = hn_comments_map.get(hn["username"], [])
        if len(comments) < 10:
            continue
        eid = f"e_hnd_{idx:05d}"
        bl = _build_blocklist_entry(
            hn_username=hn["username"], gh_obj=None, bsky_handle=None, hn_links=hn.get("links")
        )
        hn_records.append((eid, hn, comments, bl))
        entity_meta[eid] = {"discovery_source": "hn_distractor", "has_active_bluesky": False}

    rng.shuffle(gh_records)
    rng.shuffle(hn_records)

    blocklists: dict[str, dict] = {}
    eid_to_ghid: dict[str, str] = {}
    eid_to_hnid: dict[str, str] = {}

    with (out_dir / "github_profiles_raw.jsonl").open("wb") as f:
        for i, (eid, gh_deep, bl) in enumerate(gh_records):
            pid = f"gh_{i:05d}"
            eid_to_ghid[eid] = pid
            blocklists[pid] = bl
            prof = _to_github_profile(pid, gh_deep)
            f.write(orjson.dumps(prof.to_dict()) + b"\n")

    with (out_dir / "hn_profiles_raw.jsonl").open("wb") as f:
        for i, (eid, hn_obj, comments, bl) in enumerate(hn_records):
            pid = f"hn_{i:05d}"
            eid_to_hnid[eid] = pid
            blocklists[pid] = bl
            prof = _to_hn_profile(pid, hn_obj, comments)
            f.write(orjson.dumps(prof.to_dict()) + b"\n")

    entities_table: dict[str, dict] = {}
    gh_to_hn_matches: dict[str, str | None] = {}
    n_triples_included = 0
    for eid, meta in entity_meta.items():
        gh_id = eid_to_ghid.get(eid)
        hn_id = eid_to_hnid.get(eid)
        if gh_id is None and hn_id is None:
            continue
        if meta.get("has_active_bluesky") and gh_id and hn_id:
            n_triples_included += 1
        entities_table[eid] = {
            "hn": hn_id,
            "github": gh_id,
            "bluesky": None,  # Populated in Phase 2
            **meta,
        }
        if gh_id is not None:
            gh_to_hn_matches[gh_id] = hn_id

    stats = {
        "n_matchable_hn_gh": sum(1 for v in gh_to_hn_matches.values() if v is not None),
        "n_active_bsky_triples_in_matched": n_triples_included,
        "n_gh_distractor_queries": sum(1 for v in gh_to_hn_matches.values() if v is None),
        "n_total_gh_queries": len(gh_records),
        "n_total_hn_candidates": len(hn_records),
    }

    (out_dir / "ground_truth.json").write_text(
        json.dumps(
            {
                "entities": entities_table,
                "gh_to_hn_matches": gh_to_hn_matches,
                "stats": stats,
            },
            indent=2,
        )
    )
    (out_dir / "blocklist.json").write_text(json.dumps(blocklists, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch deep HN+GitHub content & build Phase 1 split")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits/phase1"))
    parser.add_argument("--n-matchable", type=int, default=100)
    parser.add_argument("--n-hn-distractors", type=int, default=150)
    parser.add_argument("--n-gh-distractors", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = asyncio.run(
        build_phase1_dataset(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            n_matchable=args.n_matchable,
            n_hn_distractors=args.n_hn_distractors,
            n_gh_distractors=args.n_gh_distractors,
            seed=args.seed,
        )
    )
    print("Phase 1 dataset stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
