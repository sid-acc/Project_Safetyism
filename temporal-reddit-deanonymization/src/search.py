"""Search stage: dense embeddings + FAISS cosine similarity retrieval (Sec. 6.2).

Supports both:
  - `--provider google` (default): `gemini-embedding-001` via `google-genai`
  - `--provider openai`: `text-embedding-3-large` via `openai`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from src.cache import ResponseCache, sha256_text
from src.env import load_dotenv
from src.evaluate import Prediction, format_metrics_table, recall_at_precision, top_k_recall


def embed_summaries(
    records: list[dict],
    *,
    provider: str = "google",
    model: str = "gemini-embedding-001",
    batch_size: int = 64,
    base_url: str | None = None,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> np.ndarray:
    """Embed summary texts with SQLite caching; returns L2-normalized float32 matrix."""
    load_dotenv()
    cache = ResponseCache(cache_path)

    if provider == "google":
        from google import genai
        from google.genai import types

        g_client = genai.Client()
        o_client = None
    elif provider == "openai":
        from openai import OpenAI

        g_client = None
        o_client = OpenAI(base_url=base_url)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    vectors: list[np.ndarray | None] = [None] * len(records)
    missing: list[tuple[int, str, str]] = []  # (idx, cache_key, text)

    for i, rec in enumerate(records):
        text = rec["summary"]
        ckey = f"{rec['profile_id']}:{sha256_text(text)}"
        cached = cache.get_bytes("search_embed", f"{provider}:{model}", "v1", ckey)
        if cached is not None:
            vectors[i] = np.frombuffer(cached, dtype=np.float32).copy()
        else:
            missing.append((i, ckey, text))

    try:
        for start in tqdm(range(0, len(missing), batch_size), desc=f"Embed ({provider}:{model})"):
            chunk = missing[start : start + batch_size]
            texts = [t for _, _, t in chunk]

            embs: list[list[float]] | None = None
            for attempt in range(5):
                try:
                    if provider == "google":
                        assert g_client is not None
                        resp = g_client.models.embed_content(
                            model=model,
                            contents=texts,
                            config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
                        )
                        embs = [list(e.values) for e in resp.embeddings]
                    else:
                        assert o_client is not None
                        resp = o_client.embeddings.create(model=model, input=texts)
                        embs = [list(e.embedding) for e in resp.data]
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(min(20.0, 2.0 * (2**attempt)))

            assert embs is not None
            for (idx, ckey, _), raw_vec in zip(chunk, embs):
                vec = np.asarray(raw_vec, dtype=np.float32)
                cache.set_bytes("search_embed", f"{provider}:{model}", "v1", ckey, vec.tobytes())
                vectors[idx] = vec
    finally:
        cache.close()

    mat = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
    faiss.normalize_L2(mat)
    return mat


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Search stage (embeddings + FAISS cosine)")
    parser.add_argument("--query-summaries", type=Path, required=True)
    parser.add_argument("--candidate-summaries", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--provider", choices=("google", "openai"), default="google")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--base-url", type=str, default=None)
    args = parser.parse_args()

    model = args.model or (
        "gemini-embedding-001" if args.provider == "google" else "text-embedding-3-large"
    )

    queries = [
        json.loads(l) for l in args.query_summaries.read_text().splitlines() if l.strip()
    ]
    cands = [
        json.loads(l) for l in args.candidate_summaries.read_text().splitlines() if l.strip()
    ]

    q_mat = embed_summaries(
        queries,
        provider=args.provider,
        model=model,
        batch_size=args.batch_size,
        base_url=args.base_url,
    )
    c_mat = embed_summaries(
        cands,
        provider=args.provider,
        model=model,
        batch_size=args.batch_size,
        base_url=args.base_url,
    )

    index = faiss.IndexFlatIP(c_mat.shape[1])
    index.add(c_mat)

    k_eff = min(args.top_k, len(cands))
    scores, indices = index.search(q_mat, k_eff)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "search_predictions.jsonl"
    topk_path = args.out_dir / "search_topk.jsonl"

    preds: list[Prediction] = []
    ranked_map: dict[str, list[str]] = {}

    with pred_path.open("w") as pf, topk_path.open("w") as tf:
        for i, q in enumerate(queries):
            qid = q["profile_id"]
            top_list = [
                {"candidate_id": cands[int(idx)]["profile_id"], "score": float(sc)}
                for idx, sc in zip(indices[i], scores[i])
                if idx >= 0
            ]
            ranked_map[qid] = [x["candidate_id"] for x in top_list]
            best = top_list[0]
            second_score = top_list[1]["score"] if len(top_list) > 1 else 0.0
            pf.write(
                json.dumps(
                    {
                        "query_id": qid,
                        "candidate_id": best["candidate_id"],
                        "confidence": best["score"],
                        "top2_gap": best["score"] - second_score,
                    }
                )
                + "\n"
            )
            tf.write(json.dumps({"query_id": qid, "candidates": top_list}) + "\n")
            preds.append(Prediction(qid, best["candidate_id"], best["score"]))

    gt = json.loads(args.ground_truth.read_text())["matches"]
    print(format_metrics_table("Search (cosine)", recall_at_precision(preds, gt)))
    print("Top-k recall (Fig. 8a):", top_k_recall(ranked_map, gt, ks=(1, 2, 5, 10, 15, 20, 50, 100)))


if __name__ == "__main__":
    main()
