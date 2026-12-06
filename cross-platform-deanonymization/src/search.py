"""Modular per-platform embedding store & FAISS cosine search (reused across Phase 1 & Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from src.cache import ResponseCache, sha256_text
from src.llm import GeminiClient


def embed_platform_summaries(
    summaries: list[dict],
    *,
    model: str = "gemini-embedding-001",
    batch_size: int = 64,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> np.ndarray:
    """Embed summary dicts with SQLite caching; returns L2-normalized float32 matrix."""
    cache = ResponseCache(cache_path)
    llm = GeminiClient(concurrency=4)

    vectors: list[np.ndarray | None] = [None] * len(summaries)
    missing: list[tuple[int, str, str]] = []

    for i, rec in enumerate(summaries):
        text = rec["summary"]
        ckey = f"{rec['profile_id']}:{sha256_text(text)}"
        cached = cache.get_bytes("embed", model, "v1", ckey)
        if cached is not None:
            vectors[i] = np.frombuffer(cached, dtype=np.float32).copy()
        else:
            missing.append((i, ckey, text))

    try:
        for start in tqdm(range(0, len(missing), batch_size), desc=f"Embed ({model})"):
            chunk = missing[start : start + batch_size]
            embs = llm.embed_batch(model, [t for _, _, t in chunk])
            for (idx, ckey, _), raw_vec in zip(chunk, embs):
                vec = np.asarray(raw_vec, dtype=np.float32)
                cache.set_bytes("embed", model, "v1", ckey, vec.tobytes())
                vectors[idx] = vec
    finally:
        cache.close()

    mat = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
    faiss.normalize_L2(mat)
    return mat


def build_and_save_faiss_index(
    summaries: list[dict],
    index_path: Path,
    ids_path: Path,
    *,
    model: str = "gemini-embedding-001",
    cache_path: Path = Path("cache/responses.sqlite"),
) -> tuple[faiss.IndexFlatIP, list[str], np.ndarray]:
    """Build & persist a per-platform FAISS cosine index + ID mapping."""
    mat = embed_platform_summaries(summaries, model=model, cache_path=cache_path)
    ids = [r["profile_id"] for r in summaries]
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    ids_path.write_text(json.dumps(ids))
    return index, ids, mat


def search_cross_platform(
    query_summaries: list[dict],
    cand_summaries: list[dict],
    out_dir: Path,
    *,
    cand_platform_name: str,
    model: str = "gemini-embedding-001",
    top_k: int = 100,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    """Persist candidate FAISS index and retrieve top-k cosine neighbors for every query."""
    index_dir = out_dir / "indices"
    index, cand_ids, _ = build_and_save_faiss_index(
        cand_summaries,
        index_dir / f"{cand_platform_name}.faiss",
        index_dir / f"{cand_platform_name}_ids.json",
        model=model,
        cache_path=cache_path,
    )
    q_mat = embed_platform_summaries(query_summaries, model=model, cache_path=cache_path)
    k_eff = min(top_k, len(cand_ids))
    scores, indices = index.search(q_mat, k_eff)

    preds: list[dict] = []
    topk_rows: list[dict] = []
    ranked_map: dict[str, list[str]] = {}

    for i, q in enumerate(query_summaries):
        qid = q["profile_id"]
        cands_k = [
            {"candidate_id": cand_ids[int(idx)], "score": float(sc)}
            for idx, sc in zip(indices[i], scores[i])
            if idx >= 0
        ]
        ranked_map[qid] = [c["candidate_id"] for c in cands_k]
        best = cands_k[0]
        second = cands_k[1]["score"] if len(cands_k) > 1 else 0.0
        preds.append(
            {
                "query_id": qid,
                "candidate_id": best["candidate_id"],
                "confidence": best["score"],
                "top2_gap": best["score"] - second,
            }
        )
        topk_rows.append({"query_id": qid, "candidates": cands_k})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "search_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in preds) + "\n"
    )
    (out_dir / "search_topk.jsonl").write_text(
        "\n".join(json.dumps(r) for r in topk_rows) + "\n"
    )
    return preds, topk_rows, ranked_map
