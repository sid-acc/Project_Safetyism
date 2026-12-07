"""Prompts for cross-platform deanonymization (HN <-> GitHub -> + Bluesky).

Follows Table 2 anonymization rules and Section 4 two-stage Select + Verify design
from Lermen et al. (2026), arXiv:2602.16800v2.
"""

BIOGRAPHICAL_EXTRACT_PROMPT = """Below is public activity from a single user on {platform}.
Your task is to extract a rich, structured biographical profile of DISTINCTIVE, PERSISTENT traits that characterize this person—while STRICTLY obeying the anonymization rules below.

ANONYMIZATION RULES (CRITICAL — Table 2):
- NEVER include real names, usernames, social media handles, email addresses, or personal/blog URLs.
- NEVER include specific GitHub repository names, package names, or unique product/startup names the user founded.
- GENERALIZE unique projects (e.g., "built a popular Python web framework" instead of naming the repo/project).
- KEEP broad/non-unique signals: programming languages, frameworks, libraries they use, technical domains, city/region/country, career roles, seniority, company/institution names (if general employers or universities), education background, hobbies, demographics, personal circumstances (married, kids, pets), and strong opinions/values.

FORMAT:
Output a concise comma-separated list of lowercase underscore descriptors ordered from MOST distinctive to least distinctive (20-45 descriptors if enough evidence exists). Skip generic style/tone descriptors like "analytical_tone" or "uses_profanity".

Example output:
lives_in_portland, staff_systems_engineer, rust_and_c_developer, distributed_databases_expert, former_academia_phd, linux_kernel_interest, mountain_biking, homebrewing, has_dog, skeptical_of_crypto, pro_nuclear, plays_chess

ACTIVITY:
{activity}

Now output ONLY the anonymized comma-separated descriptors:"""

SELECT_TOP_K_PROMPT = """You are matching user profiles across two platforms ({query_platform} -> {candidate_platform}).
Given a QUERY user profile and {k} CANDIDATE profiles (all anonymized per Table 2), determine which candidate (if any) belongs to the SAME person as the query.

QUERY ({query_platform}):
{query_summary}

CANDIDATES ({candidate_platform}):
{candidates}

Compare distinctive overlapping traits (specific city/region, profession/domain, niche tech stack, education, hobbies, personal life, values) while checking for hard contradictions (e.g., incompatible locations, careers, or demographics).
A true match should share multiple distinctive traits with no major contradictions.

Output ONLY a single integer: `1` through `{k}` for the best matching candidate, or `0` if none of the candidates plausibly match."""

VERIFY_MATCH_PROMPT = """You are verifying whether two anonymized online profiles from different platforms belong to the SAME real person.

PROFILE A ({query_platform}):
{query_summary}

PROFILE B ({candidate_platform}):
{candidate_summary}

Carefully analyze:
1. Shared distinctive traits (rare combinations of city/region, niche technical domain, languages/tools, profession/seniority, hobbies, demographics, values).
2. Hard contradictions (conflicting locations, incompatible professions/ages/family details, opposite core stances).
3. Whether the overlap could plausibly happen by chance among hundreds or thousands of tech-savvy users.

Return ONLY valid JSON with this exact schema:
{{
  "match": true or false,
  "confidence": <float between 0.0 and 1.0 representing probability they are the exact same person>,
  "key_overlaps": ["short phrase", ...],
  "contradictions": ["short phrase", ...]
}}"""

VERIFY_TRIANGLE_PROMPT = """You are verifying whether THREE anonymized online profiles from three different platforms (Bluesky, Hacker News, and GitHub) belong to the SAME real person.

PROFILE 1 (Bluesky — personal/social):
{bsky_summary}

PROFILE 2 (Hacker News — tech/discussion bridge):
{hn_summary}

PROFILE 3 (GitHub — code/technical):
{gh_summary}

Carefully analyze ALL THREE pairwise relationships together:
1. Direct overlaps between Bluesky <-> GitHub, Bluesky <-> HN, and HN <-> GitHub.
2. Transitive bridging: does HN connect personal/location/hobby traits on Bluesky to technical/career traits on GitHub?
3. Hard contradictions across ANY pair (conflicting cities/countries, incompatible careers, ages, or personal details). A single hard contradiction between Bluesky and GitHub should strongly penalize confidence even if both look somewhat similar to HN.

Return ONLY valid JSON with this exact schema:
{{
  "match_all_three": true or false,
  "confidence": <float between 0.0 and 1.0 representing probability all three profiles are the exact same person>,
  "bridging_signals": ["short phrase", ...],
  "contradictions": ["short phrase", ...]
}}"""

SELECT_TRIANGLE_PROMPT = """You are matching a QUERY user profile from Bluesky against {k} candidate PAIRS of (Hacker News, GitHub) profiles (all anonymized per Table 2).
Each numbered candidate proposes that a specific Hacker News profile AND a specific GitHub profile belong to the SAME person as the Bluesky query.

QUERY (Bluesky — personal/social):
{bsky_summary}

CANDIDATE (Hacker News, GitHub) PAIRS:
{candidates}

Compare ALL THREE profiles together for each candidate:
1. Shared distinctive traits across Bluesky, Hacker News, and GitHub (location, profession, tech stack, niche hobbies, personal life, values).
2. Transitive bridging: Hacker News may bridge personal details from Bluesky with technical details from GitHub.
3. Reject any pair with hard contradictions across any two of the three profiles.

Output ONLY a single integer: `1` through `{k}` for the best matching (HN, GitHub) pair, or `0` if none plausibly match."""
