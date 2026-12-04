# Replication Plan: Section 6 (Temporal-Split Reddit Deanonymization)

**Reference paper:** Lermen et al. (Feb 2026), *"Large-scale online deanonymization with LLMs"* (`arXiv:2602.16800v2`, local copy: `Wy4e2X-2602.16800v2.pdf`).

**Goal:** Independently verify the core ESRC framework (*Extract → Search → Reason → Calibrate*) on the **Section 6 temporal-split Reddit** benchmark (Appendix G + Appendix C baseline), starting with a fast, low-cost **pilot scale** (500 matchable queries / 1,000 candidates) before scaling to full scale (5,000 matchable queries / 10,000 candidates).

---

## Target Benchmark (Table 6, 5k Queries / 10k Candidates, $\pi = 1$)

| Method | Recall @ 90% Prec | Recall @ 98% Prec | Recall @ 99% Prec |
| :--- | :---: | :---: | :---: |
| Baseline (Narayanan–Shmatikov subreddits) | 0.4% | 0.2% | 0.2% |
| Search (Extract + `text-embedding-3-large`) | 38.3% | 20.2% | 16.0% |
| Search + Reason (Top-15 Gemini 3 Pro) | 47.8% | 28.2% | 20.3% |
| Search + Reason + Calibrate (15-round Swiss tournament) | 67.3% | 47.6% | 38.4% |

---

## Step-by-Step Roadmap

### Step 1: Data Acquisition (Path A: Arctic Shift API for Fast Pilot; Path B: Academic Torrents `.zst` for Full Scale)
- [x] Checked local disk space (672 GiB free), Python 3.12 via `uv`, and verified Arctic Shift API + Academic Torrents links.
- [x] Built resumable, rate-limit-aware Arctic Shift fetcher (`src/fetch_arctic_shift.py`) targeting general-interest subreddits across 2020–2023.
- [x] Added `.gitignore` keeping `data/` and `cache/` local-only (matching the paper's *Open Science* / privacy posture).
- [ ] Run full pilot fetch (`--target-authors 1700` for 200 dev + 500 matchable + 500 cand + 500 query distractors, or smaller initial run).

### Step 2: Data Preparation & Temporal Splitting (`src/prepare_data.py`, Appendix G.1)
- [x] Implemented Appendix G.1 filters (`span >= 1095d`, `count >= 200`, `rate <= 24/day`, bot exclusion) for both Path A (`--input-jsonl`) and Path B (`--zst-dir`).
- [x] Implemented chronological deduplication and exact $O(m)$ two-pointer optimal 365-day gap splitter (`min >= 100` comments/side).
- [x] Implemented fixed-seed disjoint `dev`/`test` partitioning with opaque IDs (`q_XXXXX`, `c_XXXXX`) and isolated `ground_truth.json`.
- [x] Verified with unit tests (`tests/test_prepare_data.py`).

### Step 3: Modular Harness, Caching, Metrics, & Classical Baseline
- [x] Project scaffolding (`pyproject.toml`, `src/`, `prompts/`, `tests/`, `.gitignore`).
- [x] SQLite response cache (`src/cache.py`) keyed by `(stage, model, prompt_hash, input_key)`.
- [x] `src/evaluate.py`: `Recall@Precision` (90%, 98%, 99%), 95% Wilson CIs, Top-$k$ recall curve (Fig. 8a), and post-hoc $\pi$ plug-in estimator (Appendix G.3).
- [x] `src/baseline.py`: Narayanan–Shmatikov rarity-weighted subreddit intersection ($\sum_{s \in S_q \cap S_c} 1/\log|U_s|$, Appendix C).
- [x] Verified with unit tests (`tests/test_eval_and_baseline.py`).

### Step 4: ESRC Stages (`prompts/` + `src/`)
- [x] `prompts/temporal_reddit.py`: Verbatim prompts from Appendix G.2 + initial synthetic `<few-shot examples>` for pairwise comparison.
- [x] `src/extract.py`: Heuristic pre-filter + LLM semantic filter + LLM trait summarizer (supports `--provider google` and `--provider openai`).
- [x] `src/search.py`: `text-embedding-3-large` embeddings + L2-normalized FAISS `IndexFlatIP` cosine top-$k$ retrieval.
- [x] `src/reason.py`: Top-15 LLM candidate selection.
- [x] `src/calibrate.py`: 15-round Swiss-system pairwise tournament + global L2-regularized Bradley–Terry MLE solver (`scipy` L-BFGS-B).
- [x] Verified with unit tests (`tests/test_extract_and_reason.py`, `tests/test_calibrate.py`).

### Step 5: Pilot Verification & Scale-Up
- [x] Completed 300-author mini-pilot fetch (`data/raw/authors.jsonl`, `429=0`) and built `data/splits/minipilot/test` (`100` matchable + `50` distractor queries vs. `250` candidates).
- [x] Ran full Gemini-only ESRC ablation (`gemini-3.8-flash` + `gemini-embedding-001`) end-to-end with `0 / 400` refusals:
  - Baseline (Narayanan raw score): `57.0%` @ 90% | `27.0%` @ 98% | `27.0%` @ 99%
  - Baseline (top-2 gap): `70.0%` @ 90% | `66.0%` @ 98% | `66.0%` @ 99%
  - Search (`gemini-embedding-001`): `78.0%` @ 90% | `51.0%` @ 98% | `50.0%` @ 99% (Top-1: 84%, Top-15: 99%)
  - Search + Reason ($k=15$): `92.0%` @ 90% | `86.0%` @ 98% | `78.0%` @ 99% (Top-1 accuracy: 92/100)
  - Search + Reason + Calibrate (15 Swiss rounds): `92.0%` @ 90% | `86.0%` @ 98% | `26.0%` @ 99% (single FP outlier at rank #27; `86/87 = 98.85%` prec before rank #88)
- [ ] Optional: Scale to full **5k / 10k** held-out test split via Path B (`.zst` dumps from Academic Torrents + Gemini Batch API at 50% off) and run Section 6.4 difficulty scaling ($K$ and $\pi$).
