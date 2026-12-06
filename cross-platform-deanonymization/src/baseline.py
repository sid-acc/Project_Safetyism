"""Classical Narayanan–Shmatikov baseline for HN <-> GitHub (Appendix C, Section 4).

Represents each sanitized profile as a binary vector over structured professional/technical
attributes (programming languages, frameworks, infrastructure, domains, roles, cities)
and ranks candidates by rarity-weighted Jaccard similarity:
    sim(a, b) = sum_{f in F_a cap F_b} w_f / sum_{f in F_a cup F_b} w_f
where w_f = 1 / log(1 + c_f).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Curated vocabulary of professional/technical/location attributes (mirrors Paper Section 4.2)
ATTRIBUTE_VOCAB: tuple[str, ...] = (
    # Programming languages
    "python", "javascript", "typescript", "rust", "golang", "java", "kotlin", "swift",
    "c++", "csharp", "ruby", "php", "scala", "elixir", "erlang", "haskell", "ocaml",
    "clojure", "lisp", "scheme", "zig", "nim", "julia", "perl", "lua", "dart", "fortran",
    "solidity", "verilog", "vhdl", "bash", "powershell", "sql", "racket", "prolog",
    # Frameworks & libraries
    "react", "nextjs", "vue", "svelte", "angular", "django", "flask", "fastapi", "rails",
    "spring", "laravel", "express", "pytorch", "tensorflow", "jax", "numpy", "pandas",
    "scipy", "sklearn", "langchain", "huggingface", "llvm", "cuda", "opengl", "vulkan",
    "webgl", "webassembly", "wasm", "electron", "flutter", "graphql", "grpc", "protobuf",
    # Infra, OS, DBs
    "linux", "nixos", "arch", "ubuntu", "debian", "freebsd", "openbsd", "macos", "windows",
    "docker", "kubernetes", "terraform", "ansible", "aws", "gcp", "azure", "cloudflare",
    "postgres", "postgresql", "mysql", "sqlite", "redis", "mongodb", "clickhouse", "kafka",
    "elasticsearch", "duckdb", "snowflake", "spark", "hadoop", "nginx", "caddy", "systemd",
    "vim", "neovim", "emacs", "tmux", "git", "jj", "bazel", "cmake", "nix",
    # Domains & roles
    "compiler", "compilers", "database", "databases", "distributed", "networking",
    "cryptography", "security", "infosec", "reverse engineering", "embedded", "firmware",
    "robotics", "fpga", "kernel", "graphics", "gamedev", "bioinformatics", "genomics",
    "fintech", "trading", "quant", "devops", "sre", "frontend", "backend", "fullstack",
    "founder", "cto", "staff engineer", "principal engineer", "phd", "postdoc", "professor",
    "machine learning", "deep learning", "nlp", "computer vision", "ai safety", "alignment",
    "robotics", "aerospace", "hardware", "pcb", "audio", "dsp", "synth",
    # Major cities / regions
    "san francisco", "bay area", "seattle", "portland", "new york", "nyc", "brooklyn",
    "boston", "austin", "chicago", "los angeles", "denver", "atlanta", "washington dc",
    "london", "berlin", "munich", "zurich", "amsterdam", "paris", "dublin", "stockholm",
    "toronto", "vancouver", "montreal", "sydney", "melbourne", "singapore", "tokyo",
    "bangalore", "bengaluru", "tel aviv", "barcelona", "madrid", "prague", "warsaw",
    "canada", "germany", "france", "uk", "switzerland", "netherlands", "australia", "japan",
    "india", "sweden", "norway", "finland", "poland", "spain", "brazil", "israel",
    # Hobbies / lifestyle
    "cycling", "biking", "running", "marathon", "climbing", "hiking", "skiing", "sailing",
    "woodworking", "photography", "chess", "poker", "cooking", "baking", "sourdough",
    "coffee", "espresso", "homebrewing", "gardening", "guitar", "piano", "music",
    "ham radio", "3d printing", "lego", "board games", "scifi", "anime", "manga",
)

_ATTR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (term, re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE))
    for term in dict.fromkeys(ATTRIBUTE_VOCAB)
]


def extract_attribute_set(profile: dict) -> set[str]:
    """Extract binary attribute presence set from a sanitized NormalizedProfile."""
    blob = "\n".join(
        f"{it.get('context', '')} {it.get('text', '')}" for it in (profile.get("items") or [])
    )
    feats: set[str] = set()
    for term, pat in _ATTR_PATTERNS:
        if pat.search(blob):
            feats.add(term)
    return feats


def run_jaccard_baseline(
    query_profiles: list[dict],
    candidate_profiles: list[dict],
    *,
    top_k: int = 50,
) -> tuple[list[dict], dict[str, list[str]]]:
    """Compute rarity-weighted Jaccard matching (Appendix C, Section 4)."""
    q_ids = [p["profile_id"] for p in query_profiles]
    c_ids = [p["profile_id"] for p in candidate_profiles]
    q_sets = [extract_attribute_set(p) for p in query_profiles]
    c_sets = [extract_attribute_set(p) for p in candidate_profiles]

    freq: Counter[str] = Counter()
    for s in q_sets:
        freq.update(s)
    for s in c_sets:
        freq.update(s)

    weights = {f: 1.0 / math.log(1.0 + cnt) for f, cnt in freq.items() if cnt > 0}
    c_wsum = [sum(weights.get(f, 0.0) for f in s) for s in c_sets]

    predictions: list[dict] = []
    topk_map: dict[str, list[str]] = {}

    for qi, qid in enumerate(q_ids):
        qs = q_sets[qi]
        q_wsum = sum(weights.get(f, 0.0) for f in qs)
        scores = np.zeros(len(c_ids), dtype=np.float64)
        if q_wsum > 0:
            for ci, cs in enumerate(c_sets):
                inter = qs & cs
                if not inter:
                    continue
                inter_w = sum(weights.get(f, 0.0) for f in inter)
                union_w = q_wsum + c_wsum[ci] - inter_w
                if union_w > 0:
                    scores[ci] = inter_w / union_w

        order = np.argsort(scores)[::-1][: min(top_k, len(c_ids))]
        topk_map[qid] = [c_ids[int(j)] for j in order]
        best_idx = int(order[0])
        best_score = float(scores[best_idx])
        second_score = float(scores[int(order[1])]) if len(order) > 1 else 0.0
        predictions.append(
            {
                "query_id": qid,
                "candidate_id": c_ids[best_idx] if best_score > 0 else None,
                "confidence": best_score,
                "top2_gap": best_score - second_score,
                "n_query_features": len(qs),
            }
        )

    return predictions, topk_map
