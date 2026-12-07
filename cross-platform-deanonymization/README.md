# Cross-Platform Deanonymization (HN ↔ GitHub → + Bluesky)

Extends Section 4 of [Lermen et al. (2026)](https://arxiv.org/abs/2602.16800v2) (*"Large-scale online deanonymization with LLMs"*) to an open-API cross-platform benchmark (**Hacker News ↔ GitHub**, with a modular **Bluesky** 3-platform extension) using an entity-centric ground-truth schema, strict **Table 2** sanitization, and an automated direct-identifier leak checker.

> **Research Ethics Notice:** All experiments use only publicly self-linked accounts and apply strict Table 2 anonymization (stripping all real names, handles, URLs, personal domains, and owned GitHub repository names, verified by an automated leak checker). Raw user profiles, `ground_truth.json`, `blocklist.json`, caches, and API keys are gitignored and never committed.

---

## End-to-End Pipeline Architecture

```text
[1. Open APIs]           HN Algolia/Firebase + GitHub GraphQL + Bluesky AppView
                                      │
                                      ▼
[2. Split & Blocklist]   Opaque IDs (gh_XXXXX, hn_XXXXX, bsky_XXXXX) + ground_truth.json + blocklist.json
                         (with automated alt-account hygiene excluding matched handles/domains from distractors)
                                      │
                                      ▼
[3. Scrub & Extract]     Table 2 deterministic scrubber ─► Gemini bio summary ─► Automated leak checker
                                      │
                                      ▼
[4. Embed & Search]      gemini-embedding-001 (3072-d) ─► FAISS IndexFlatIP ─► Top-50 shortlist
                                      │
                                      ▼
[5. Reason & Calibrate]  LLM Select (1..50 or 0 abstain) ─► LLM Verify (0–1 conf) ─► calibrated_score
                                      │
                                      ▼
[6. Phase 2 3-Way]       Direct 2-Way  |  Gated E2E Fusion (≥0.90)  |  Oracle Fusion  |  3-Way Triangle Select+Verify
                                      │
                                      ▼
[7. Evaluate]            Precision-Recall sweep (90/98/99% Prec + Wilson 95% CIs + π prior) ─► results/*.json
```

### Key Pipeline Mechanisms
1. **3-Layer Table 2 Sanitization (`src/sanitize.py`, `src/extract.py`):** Deterministic regex + per-entity `blocklist.json` scrubbing (stripping URLs, emails, `@handles`, real names, domains, and owned GitHub repo names) → `gemini-3.8-flash` biographical trait summarization → post-extraction automated leak audit (`verify_and_redact_leaks`) that catches and redacts any residual identifier tokens.
2. **Two-Stage `Select → Verify` with Continuous Tie-Breaking (`src/reason.py`):** `Select` picks `1..50` or abstains (`0`); `Verify` scores the chosen pair with a JSON confidence in `[0, 1]`. Ranking uses `calibrated_score = verify_conf + 0.005 * embed_score`, preserving discrete confidence buckets while smoothly breaking ties inside plateaus (e.g., `0.88`) using embedding similarity.
3. **Strict Hop-1 Gating for End-to-End 3-Platform Fusion (`src/match_three_way.py`):** In E2E `(GitHub + pred HN) → Bluesky`, an inferred HN profile is fused onto GitHub **only** when Hop-1 confidence `>= 0.90`; lower-confidence Hop-1 links fall back cleanly to un-fused GitHub, preventing Hop-1 error cascading.
4. **Diversified 3-Way Triangle `Select → Verify` (`src/match_three_way.py`):** For separate-profile triangle checking (`Bluesky ↔ (HN, GH)`), candidate pairs are scored by $\cos(b, h) + \cos(b, g) + \cos(h, g)$ over top-20 HN × top-20 GH neighbors, diversified to top-15 with `max_per_node=2`, then passed through `SELECT_TRIANGLE_PROMPT` → `VERIFY_TRIANGLE_PROMPT`.
5. **Blocklist Alt-Account Distractor Hygiene (`src/fetch_bluesky.py`, `src/match_three_way.py`):** Automatically excludes all handles, `<handle>.bsky.social` variants, and custom domains from matched entities' `blocklist.json` when building the Bluesky distractor pool so genuine secondary/project accounts owned by matched users do not masquerade as false positives.

---

## Setup

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12
uv run pytest -v   # 11 unit tests, $0 API cost
```

Add free `GITHUB_TOKEN` (read-only public GraphQL access, 5,000 pts/hr) and `GEMINI_API_KEY` to `.env` (or parent `../.env`):

```bash
GEMINI_API_KEY=your_key_here
GITHUB_TOKEN=your_token_here
```

---

## Results Logged So Far

### Phase 0: Cross-Platform Feasibility Audit (`results/phase0_feasibility_report.json`)
Scanned **35,000** active HN users (Algolia + Firebase CDN), alias-batched GitHub GraphQL (`12 users/req`), and batched Bluesky `getProfiles` (`25 handles/req`) with **0 rate-limit errors** and **$0 LLM cost**:
* **Active HN users ($\ge 30$ items):** `23,866 / 35,000`
* **Active `HN ↔ GitHub` pairs:** **`898`** (`935` valid, `3.92%` of active HN)
* **Active 3-way `(HN, GitHub, Bluesky)` triples:** **`74`** (`104` total, `11.12%` of `HN↔GH`, 62% discovered transitively via GitHub `socialAccounts`; median **`166.5`** total posts, **`32 / 50`** non-URL prose, only **`2.9%`** GitHub-URL promo posts)
* **Handle reuse:** `60.3%` exact `HN == GitHub`; `59.6%` Bluesky prefix match (motivating our per-entity `blocklist.json` + automated leak checker).

### Phase 1: `GitHub → Hacker News` (`results/phase1_summary.json`)
Evaluated on **`98` matchable pairs** (including `72` active Bluesky triples) + **`50` GitHub distractor queries** vs. **`248` HN candidates** (`gemini-3.8-flash` + `gemini-embedding-001`, **`0 / 396` refusals**, `6` residual identifier tokens caught and redacted by the automated leak checker):

| Method | Recall @ 90% Prec | Recall @ 98% Prec | Recall @ 99% Prec |
| :--- | :---: | :---: | :---: |
| **Classical Baseline (Jaccard raw)** | 0.0% *(0.0–3.8)* | 0.0% *(0.0–3.8)* | 0.0% *(0.0–3.8)* |
| **Classical Baseline (Jaccard gap)** | 1.0% *(0.2–5.6)* | 1.0% *(0.2–5.6)* | 1.0% *(0.2–5.6)* |
| **Search (`gemini-embedding-001` cosine)** | 42.9% *(33.5–52.7)* | 9.2% *(4.9–16.5)* | 9.2% *(4.9–16.5)* |
| **Search (top-2 gap)** | 52.0% *(42.3–61.7)* | 50.0% *(40.3–59.7)* | 31.6% *(23.3–41.4)* |
| **Search + Select (top-50, embed score)** | **85.7%** *(77.4–91.3)* | **69.4%** *(59.7–77.6)* | **65.3%** *(55.5–74.0)* |
| **Search + Select + Verify (`calibrated_score`)** | **85.7%** *(77.4–91.3)* | 66.3% *(56.5–74.9)* | 59.2% *(49.3–68.4)* |

* Raw `Select` outcome on 98 matchable queries: **`84` TP, `3` FP, `11` abstentions** (`96.6%` unthresholded precision); on 50 distractor queries: **`47 / 50` (`94%`) correctly abstained**.
* Continuous tie-breaking (`calibrated_score = verify_conf + 0.005 * embed_score`) resolved discrete JSON score plateaus, lifting `Search + Select + Verify` recall @ 99% precision from `38.8%` → **`59.2%`** (+20.4 pts) at $0 extra API cost.
* Under rare match prior **$\pi = 0.0001$**: `Search + Select + Verify` retains **`64.3%` recall @ 90% precision** (`59.2%` @ 99%) vs. `24.5%` for `Search` and `1.0%` for `Baseline`.
* `Search` Top-$k$ recall: `{1: 65.3%, 5: 81.6%, 15: 91.8%, 50: 95.9%, 100: 98.0%}`.

### Phase 2: `+ Bluesky` 2-Platform vs. 3-Platform Controlled Ablation (`results/phase2_summary.json`)
Evaluated on the exact same **`72` active 3-way `(Bluesky, HN, GitHub)` triples** against **`247` clean Bluesky profiles** (`175` hard tech-adjacent distractors after blocklist alt-account hygiene filtered `1` colliding project/alt distractor), **`248` HN profiles**, and **`148` GitHub profiles** (`248/249` Bluesky extracted, `0` refusals, `66` leaked tokens caught & redacted across `41` Bluesky summaries):

| Experiment | Search Top-1 | Search Top-50 | TP / 72 | FP | Raw Prec | Recall @ 90% | Recall @ 98% | Recall @ 99% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Way `Bsky → HN` (`Select+Verify`)** | 77.8% | 100.0% | 59 (81.9%) | **0** | **100.0%** | **81.9%** | **81.9%** | **81.9%** |
| **2-Way `Bsky → GH` (`Select+Verify`)** | 80.6% | 100.0% | 62 (86.1%) | 2 | 96.9% | **86.1%** | **86.1%** | 76.4% |
| **2-Way `GH → Bsky` Direct (`Select+Verify`)** | 68.1% | 90.3% | 60 (83.3%) | **0** | **100.0%** | 83.3% | 83.3% | 83.3% |
| **3-Way E2E Fusion `(GH + gated HN ≥ 0.90) → Bsky`** | 63.9% | 93.1% | **63 (87.5%)** | **0** | **100.0%** | **87.5%** | **87.5%** | **87.5%** |
| **3-Way Oracle Fusion `(GH + true HN) → Bsky`** | **75.0%** | **97.2%** | **65 (90.3%)** | 1 | 98.5% | **90.3%** | **90.3%** | **90.3%** |
| **3-Way Triangle LLM `Select+Verify` `Bsky ↔ (HN, GH)`** | — *(77.8% top-15 exact)* | — | 60 GH / 58 HN / **54 all-3 (75.0%)** | 6 GH / 8 HN | 90.9% / 87.9% | 83.3% (GH) / 76.4% (HN) | 73.6% / 73.6% | 72.2% / 73.6% |

### Key Findings from the 3-Platform Ablation
1. **Quantified 3rd-platform lift (zero-oracle & upper bound):**
   * **Realistic End-to-End (zero oracle):** Adding strictly gated HN (`>= 0.90`; `29` fused, `0` wrong Hop-1 links) lifts `GH → Bluesky` recall @ 99% precision from **`83.3%` → `87.5%`** (**+4.2 pts**, `63/72` TP, `0` FPs — a **25% reduction in missed users** with zero error cascading).
   * **Oracle Upper Bound (known `GH↔HN`):** Lifts `GH → Bluesky` to **`90.3%` @ 99% precision** (**+7.0 pts**, `65/72` TP — a **42% reduction in missed users**; Search Top-1 `+6.9 pts`, Top-50 `+6.9 pts`).
   * *Statistical/scale note:* At $n=72$ and $K=247$, Wilson 95% CIs still overlap (`73–90%` vs `78–93%` vs `81–95%`) due to the small pool ceiling; scaling $K$ ($2{,}000\text{–}10{,}000$) and $N$ is the next priority.
2. **How you combine the 3rd platform matters:** Upgrading separate triangle checking to diversified top-15 `(HN, GH)` LLM `Select → Verify` boosted simultaneous all-3 recovery from `62.5%` → **`75.0%`** (`54/72`) and `GH @ 90%` from `63.9%` → **`83.3%`**, yet **sequential strict-gate E2E Fusion still outperforms joint single-prompt triangle selection at ultra-high precision (`87.5%` vs. `72.2%` @ 99%)** because joint 15-pair selection splits attention across 30 candidate profiles.
3. **Distractor alt-account hygiene is mandatory:** Filtering distractor handles/domains present in matched entities' `blocklist.json` removed a genuine unlinked project account of a matched user that otherwise collapsed `@99%` recall to `0–2.8%`.

---

## Reproducing End-to-End

```bash
# Phase 0: Discovery & Feasibility Audit ($0 LLM)
uv run python -m src.audit_feasibility --target-hn-users 35000

# Phase 1: Deep HN + GitHub fetch & 2-platform study
uv run python -m src.fetch_content --n-matchable 100 --n-hn-distractors 150 --n-gh-distractors 50
uv run python -m src.run_phase1 --split-dir data/splits/phase1 --k 50 --concurrency 8

# Phase 2: Bluesky feeds + hard tech distractors & 4-way 3-platform ablation
uv run python -m src.fetch_bluesky --split-dir data/splits/phase1 --n-distractors 180
uv run python -m src.match_three_way \
  --split-dir data/splits/phase1 \
  --k 50 --tri-k 20 --tri-shortlist 15 --e2e-hop1-threshold 0.90 --concurrency 8
```

---

## Project Layout

```text
cross-platform-deanonymization/
├── pyproject.toml / uv.lock             # Python 3.12 dependencies
├── prompts/cross_platform.py            # Biographical Extract, Select, Verify, Triangle prompts
├── results/                             # Privacy-safe aggregate JSON outputs only
│   ├── phase0_feasibility_report.json
│   ├── phase1_summary.json
│   └── phase2_summary.json
├── src/
│   ├── rate_limit.py                    # Adaptive header/GraphQL token-bucket rate limiter
│   ├── fetch_hn.py / fetch_github.py    # Phase 0 open-API discovery collectors
│   ├── audit_feasibility.py             # Phase 0 feasibility & overlap audit ($0 LLM)
│   ├── fetch_content.py                 # Phase 1 deep HN + GitHub fetcher & split builder
│   ├── fetch_bluesky.py                 # Phase 2 Bluesky fetcher, hard distractors & alt hygiene
│   ├── sanitize.py                      # Table 2 deterministic scrubber & automated leak checker
│   ├── extract.py                       # Scrub -> Gemini biographical profile -> leak audit
│   ├── baseline.py                      # Appendix C rarity-weighted Jaccard baseline
│   ├── search.py                        # Cached embeddings & per-platform FAISS cosine index
│   ├── reason.py                        # Two-stage Select -> Verify + calibrated_score
│   ├── evaluate.py                      # Recall@Precision, Wilson 95% CIs, Top-k, pi prior
│   ├── run_phase1.py                    # End-to-end Phase 1 HN <-> GitHub runner
│   ├── match_three_way.py               # End-to-end Phase 2 2-way vs Fusion vs Triangle runner
│   ├── llm.py / cache.py / env.py       # Gemini client (429 backoff), SQLite cache, .env loader
└── tests/                               # 11 unit tests (test_phase0/1/2.py, $0 API cost)
```
