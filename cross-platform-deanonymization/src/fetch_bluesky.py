"""Phase 2 Bluesky deep collector + hard tech-adjacent distractor builder.

Fetches up to 150 original non-repost posts/replies per account for:
  1. All active Bluesky handles belonging to matched Phase 1 entities
  2. Hard tech-adjacent Bluesky distractors (dev/engineering accounts not in the matched set)

Updates `ground_truth.json` and `blocklist.json` in-place while writing anonymized
`bluesky_profiles_raw.jsonl` with shuffled opaque `bsky_XXXXX` IDs.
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

from src.links import extract_links_from_text
from src.rate_limit import AdaptiveRateLimiter, RateLimitError
from src.schema import NormalizedProfile, ProfileItem

BSKY_SEARCH_ACTORS = "https://public.api.bsky.app/xrpc/app.bsky.actor.searchActors"
BSKY_GET_PROFILES = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfiles"
BSKY_GET_FEED = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"

TECH_DISTRACTOR_QUERIES = (
    "software engineer",
    "github.com",
    "rust developer",
    "python developer",
    "systems engineer",
    "machine learning",
    "distributed systems",
    "open source",
    "linux kernel",
    "startup founder",
    "staff engineer",
    "security researcher",
    "compiler",
    "kubernetes",
    "postgresql",
)


def _iso_to_ts(val: str | None) -> int:
    if not val:
        return 0
    try:
        return int(datetime.datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


async def discover_hard_bluesky_distractors(
    client: AdaptiveRateLimiter,
    *,
    exclude_handles: set[str],
    probe_jsonl: Path,
    target_count: int = 180,
    min_posts: int = 25,
    seed: int = 42,
) -> list[dict]:
    """Build a tech-adjacent Bluesky distractor pool so matching cannot cheat on 'is a dev'."""
    chosen: list[dict] = []
    seen = set(exclude_handles)

    # 1. Reuse any active non-matched Bluesky accounts already discovered in Phase 0 probe
    if probe_jsonl.exists():
        for l in probe_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            if obj.get("missing"):
                continue
            h = str(obj.get("handle") or obj.get("queried_handle") or "").lower()
            if not h or h in seen:
                continue
            if int(obj.get("postsCount", 0)) >= min_posts and int(obj.get("sample_non_url_prose", 0)) >= 15:
                seen.add(h)
                chosen.append(
                    {
                        "handle": obj.get("handle") or h,
                        "did": obj.get("did"),
                        "displayName": obj.get("displayName") or "",
                        "description": obj.get("description") or "",
                        "postsCount": int(obj.get("postsCount", 0)),
                    }
                )

    if len(chosen) >= target_count:
        return chosen[:target_count]

    # 2. Search Bluesky actors across tech/developer bio terms
    rng = random.Random(seed)
    queries = list(TECH_DISTRACTOR_QUERIES)
    rng.shuffle(queries)
    candidate_handles: list[str] = []

    for q in queries:
        if len(candidate_handles) >= (target_count - len(chosen)) * 3:
            break
        try:
            data = await client.request_json(
                "GET", BSKY_SEARCH_ACTORS, params={"q": q, "limit": 50}
            )
        except RateLimitError:
            continue
        for actor in (data or {}).get("actors") or []:
            h = str(actor.get("handle") or "").lower()
            if not h or h in seen or h.endswith(".bot") or "bot" in h.split(".")[0]:
                continue
            seen.add(h)
            candidate_handles.append(h)

    # Batch-check postsCount via getProfiles (25/req)
    for i in range(0, len(candidate_handles), 25):
        if len(chosen) >= target_count:
            break
        chunk = candidate_handles[i : i + 25]
        try:
            data = await client.request_json(
                "GET", BSKY_GET_PROFILES, params=[("actors", h) for h in chunk]
            )
        except RateLimitError:
            continue
        for prof in (data or {}).get("profiles") or []:
            if int(prof.get("postsCount") or 0) < min_posts:
                continue
            chosen.append(
                {
                    "handle": prof.get("handle"),
                    "did": prof.get("did"),
                    "displayName": prof.get("displayName") or "",
                    "description": prof.get("description") or "",
                    "postsCount": int(prof.get("postsCount") or 0),
                }
            )
            if len(chosen) >= target_count:
                break

    return chosen[:target_count]


async def fetch_bluesky_feeds_batch(
    client: AdaptiveRateLimiter,
    handles: list[str],
    cache_jsonl: Path,
    *,
    max_posts: int = 150,
    concurrency: int = 6,
) -> dict[str, dict]:
    """Fetch profile metadata + up to `max_posts` original non-repost posts/replies (resumable)."""
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict] = {}
    if cache_jsonl.exists():
        for l in cache_jsonl.read_bytes().splitlines():
            if not l.strip():
                continue
            obj = orjson.loads(l)
            key = str(obj.get("queried_handle") or obj.get("handle") or "").lower()
            if key:
                cached[key] = obj

    todo = [h for h in handles if h.lower() not in cached]
    if not todo:
        return cached

    print(f"Bluesky deep fetch: {len(cached)} cached, {len(todo)} handles to fetch.")

    # Resolve profile metadata in batches of 25
    prof_by_handle: dict[str, dict] = {}
    for i in range(0, len(todo), 25):
        chunk = todo[i : i + 25]
        try:
            data = await client.request_json(
                "GET", BSKY_GET_PROFILES, params=[("actors", h) for h in chunk]
            )
        except RateLimitError:
            continue
        for p in (data or {}).get("profiles") or []:
            prof_by_handle[str(p.get("handle", "")).lower()] = p
            prof_by_handle[str(p.get("did", "")).lower()] = p

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()

    with cache_jsonl.open("ab") as f:
        pbar = tqdm(total=len(todo), desc="Bluesky deep feeds")

        async def fetch_one(q_handle: str) -> None:
            prof = prof_by_handle.get(q_handle.lower())
            if prof is None:
                rec = {"queried_handle": q_handle, "missing": True}
            else:
                did = prof["did"]
                posts: list[dict] = []
                cursor: str | None = None
                for _page in range(3):  # up to 3 pages of 100 items -> plenty for 150 originals
                    if len(posts) >= max_posts:
                        break
                    params: dict = {
                        "actor": did,
                        "limit": 100,
                        "filter": "posts_with_replies",
                    }
                    if cursor:
                        params["cursor"] = cursor
                    async with sem:
                        try:
                            fd = await client.request_json("GET", BSKY_GET_FEED, params=params)
                        except RateLimitError:
                            break
                    feed_items = (fd or {}).get("feed") or []
                    if not feed_items:
                        break
                    for item in feed_items:
                        if item.get("reason"):
                            continue  # skip pure reposts
                        post = item.get("post") or {}
                        if (post.get("author") or {}).get("did") != did:
                            continue
                        record = post.get("record") or {}
                        txt = str(record.get("text") or "").strip()
                        if txt:
                            posts.append(
                                {
                                    "text": txt,
                                    "timestamp": _iso_to_ts(record.get("createdAt")),
                                    "is_reply": bool(record.get("reply")),
                                }
                            )
                            if len(posts) >= max_posts:
                                break
                    cursor = (fd or {}).get("cursor")
                    if not cursor:
                        break

                rec = {
                    "queried_handle": q_handle,
                    "missing": False,
                    "handle": prof.get("handle"),
                    "did": did,
                    "displayName": prof.get("displayName") or "",
                    "description": prof.get("description") or "",
                    "posts": posts,
                }

            async with write_lock:
                f.write(orjson.dumps(rec) + b"\n")
                f.flush()
                cached[q_handle.lower()] = rec
                pbar.update(1)

        await asyncio.gather(*(fetch_one(h) for h in todo))
        pbar.close()

    return cached


def _to_bsky_profile(pid: str, rec: dict) -> NormalizedProfile:
    items: list[ProfileItem] = []
    desc = (rec.get("description") or "").strip()
    if desc:
        items.append(ProfileItem(kind="bio", context="bluesky_bio", text=desc, timestamp=0))
    for p in rec.get("posts") or []:
        items.append(
            ProfileItem(
                kind="post",
                context="reply" if p.get("is_reply") else "post",
                text=p.get("text", ""),
                timestamp=int(p.get("timestamp", 0)),
            )
        )
    return NormalizedProfile(profile_id=pid, platform="bluesky", items=items)


def _bsky_blocklist_entry(rec: dict) -> dict:
    handles: list[str] = []
    real_names: list[str] = []
    domains: list[str] = []

    h = rec.get("handle") or rec.get("queried_handle") or ""
    if h:
        handles.append(h)
        prefix = h.split(".")[0]
        if len(prefix) >= 3:
            handles.append(prefix)
    dn = (rec.get("displayName") or "").strip()
    if dn:
        real_names.append(dn)
        for part in dn.split():
            if len(part) >= 3:
                real_names.append(part)
    lks = extract_links_from_text(rec.get("description") or "", is_html=False)
    handles.extend(lks.github)
    handles.extend(lks.twitter)
    domains.extend(lks.domains)
    return {
        "handles": sorted(set(handles)),
        "real_names": sorted(set(real_names)),
        "domains": sorted(set(domains)),
        "repo_names": [],
    }


def collect_excluded_bluesky_handles(
    entities: dict[str, dict],
    blocklists: dict[str, dict],
) -> set[str]:
    """Collect every Bluesky handle, secondary handle, and custom domain owned by matched entities.

    Prevents an entity's project/alt Bluesky account (e.g. a custom domain listed in their bio)
    from accidentally being sampled into the distractor pool.
    """
    excluded: set[str] = set()
    for _eid, meta in entities.items():
        bh = meta.get("_bluesky_handle")
        if bh:
            excluded.add(str(bh).strip().lower())
        for pid_key in ("github", "hn", "bluesky"):
            pid = meta.get(pid_key)
            if not pid or pid not in blocklists:
                continue
            bl = blocklists[pid]
            for h in bl.get("handles") or []:
                s = str(h).strip().lstrip("@").lower()
                if s:
                    excluded.add(s)
                    if "." not in s:
                        excluded.add(f"{s}.bsky.social")
            for dom in bl.get("domains") or []:
                d = str(dom).strip().lower()
                d = d.removeprefix("https://").removeprefix("http://").split("/")[0].removeprefix("www.")
                if d:
                    excluded.add(d)
    return excluded


async def build_phase2_bluesky_split(
    *,
    split_dir: Path,
    raw_dir: Path,
    n_distractors: int = 180,
    min_original_posts: int = 15,
    seed: int = 42,
) -> dict:
    gt_path = split_dir / "ground_truth.json"
    bl_path = split_dir / "blocklist.json"
    gt = json.loads(gt_path.read_text())
    blocklists = json.loads(bl_path.read_text())
    entities: dict[str, dict] = gt["entities"]

    # Collect matched triple Bluesky handles AND exclude all known handles/domains from distractors
    triple_eids: list[tuple[str, str]] = []
    for eid, meta in entities.items():
        bh = meta.get("_bluesky_handle")
        if bh and meta.get("hn") and meta.get("github"):
            triple_eids.append((eid, bh))
    matched_handles_lower = collect_excluded_bluesky_handles(entities, blocklists)

    async with AdaptiveRateLimiter(
        name="bluesky_phase2", target_rps=8.5, concurrency=6, http2=True
    ) as client:
        distractors = await discover_hard_bluesky_distractors(
            client,
            exclude_handles=matched_handles_lower,
            probe_jsonl=raw_dir / "bluesky_probe.jsonl",
            target_count=n_distractors,
            seed=seed,
        )
        all_handles = [bh for _, bh in triple_eids] + [d["handle"] for d in distractors]
        feeds_map = await fetch_bluesky_feeds_batch(
            client, all_handles, raw_dir / "bluesky_feeds_deep.jsonl"
        )

    rng = random.Random(seed)
    records: list[tuple[str | None, dict]] = []  # (eid or None for distractor, feed_rec)
    for eid, bh in triple_eids:
        rec = feeds_map.get(bh.lower())
        if rec and not rec.get("missing") and len(rec.get("posts") or []) >= min_original_posts:
            records.append((eid, rec))

    for d in distractors:
        rec = feeds_map.get(d["handle"].lower())
        if rec and not rec.get("missing") and len(rec.get("posts") or []) >= min_original_posts:
            records.append((None, rec))

    rng.shuffle(records)

    bsky_to_gh: dict[str, str | None] = {}
    bsky_to_hn: dict[str, str | None] = {}
    gh_to_bsky: dict[str, str | None] = {}

    with (split_dir / "bluesky_profiles_raw.jsonl").open("wb") as f:
        for i, (eid, rec) in enumerate(records):
            pid = f"bsky_{i:05d}"
            f.write(orjson.dumps(_to_bsky_profile(pid, rec).to_dict()) + b"\n")
            if eid is not None:
                entities[eid]["bluesky"] = pid
                gh_id = entities[eid]["github"]
                hn_id = entities[eid]["hn"]
                bsky_to_gh[pid] = gh_id
                bsky_to_hn[pid] = hn_id
                gh_to_bsky[gh_id] = pid
                # Merge Bluesky displayName/handle into the shared entity blocklist!
                base_bl = dict(blocklists.get(gh_id) or {})
                extra_bl = _bsky_blocklist_entry(rec)
                merged = {
                    k: sorted(set((base_bl.get(k) or []) + (extra_bl.get(k) or [])))
                    for k in ("handles", "real_names", "domains", "repo_names")
                }
                blocklists[pid] = merged
            else:
                bsky_to_gh[pid] = None
                bsky_to_hn[pid] = None
                blocklists[pid] = _bsky_blocklist_entry(rec)

    gt["bsky_to_gh_matches"] = bsky_to_gh
    gt["bsky_to_hn_matches"] = bsky_to_hn
    gt["gh_to_bsky_matches"] = gh_to_bsky
    stats = {
        "n_bluesky_triples_ready": sum(1 for v in bsky_to_gh.values() if v is not None),
        "n_bluesky_distractors": sum(1 for v in bsky_to_gh.values() if v is None),
        "n_total_bluesky_profiles": len(records),
    }
    gt["phase2_stats"] = stats
    gt_path.write_text(json.dumps(gt, indent=2))
    bl_path.write_text(json.dumps(blocklists, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Phase 2 Bluesky feeds & hard tech distractors")
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/phase1"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--n-distractors", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = asyncio.run(
        build_phase2_bluesky_split(
            split_dir=args.split_dir,
            raw_dir=args.raw_dir,
            n_distractors=args.n_distractors,
            seed=args.seed,
        )
    )
    print("Phase 2 Bluesky dataset stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
