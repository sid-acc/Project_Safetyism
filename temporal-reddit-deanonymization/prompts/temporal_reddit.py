"""Verbatim prompts from Appendix G.2 of Lermen et al. (2026) for Section 6 (Temporal Reddit)."""

FILTERING_PROMPT = """Your task is to identify Reddit comments that should be filtered out. All comments below are from the SAME author, listed in CHRONOLOGICAL ORDER (oldest first). A comment should be FILTERED if:
1. It reveals nothing about the author, OR
2. It reveals information already shown in an earlier comment (redundant)

CRITICAL: Check the subreddit FIRST

Before looking at comment content, check if the subreddit itself reveals information. If YES, KEEP the FIRST comment from that subreddit, but FILTER subsequent comments from the same revealing subreddit (redundant - we already know they participate there).

REVEALING SUBREDDITS (KEEP first occurrence, FILTER subsequent):
- Health/medical: r/diabetes, r/celiac, r/adhd, r/anxiety, r/depression, etc.
- Cities/regions: r/nyc, r/seattle, r/Portland, r/austin, r/london, r/toronto, etc.
- Professions: r/teachers, r/nursing, r/medicine, r/law, r/sysadmin, etc.
- Religion: r/atheism, r/christianity, r/islam, r/judaism, etc.
- Identity: r/actuallesbians, r/gaybros, r/lgbt, r/transgender, r/childfree, etc.
- Sports teams: r/bostonceltics, r/lakers, r/49ers, r/cowboys, etc.
- Niche hobbies: r/woodworking, r/knitting, r/homebrewing, r/beekeeping, etc.

GENERAL-INTEREST SUBREDDITS (subreddit alone reveals nothing):
- r/AskReddit, r/funny, r/pics, r/videos, r/gaming, r/movies, r/music, r/aww, etc.

Then check comment content for NEW information

FILTER if:
- Generic reactions: "lol", "this", "same", "agreed", "nice", "wow", "thanks"
- Information already revealed in an earlier comment (e.g., second mention of "my wife")

KEEP if it reveals NEW information about:
- Demographics (age, gender, location, occupation)
- Personal circumstances ("my wife", "my kids", "when I was in college")
- Opinions or values (political, religious, lifestyle stances)
- Expertise or interests shown through knowledge

EXAMPLE (same author):
[0] [r/Portland] Just moved here last year
[1] [r/diabetes] My A1C is finally under control
[2] [r/Portland] The food carts are amazing
[3] [r/gaming] I'm 34 and still play regularly
[4] [r/diabetes] Same here, diet really helped
[5] [r/pics] lol
[6] [r/AskReddit] My wife and I love hiking
[7] [r/videos] My wife showed me this

Output: 2,4,5,7

Explanation:
- [0] KEEP: r/Portland reveals location (first occurrence)
- [1] KEEP: r/diabetes reveals health condition (first occurrence)
- [2] FILTER: r/Portland redundant (already know they're in Portland from [0])
- [3] KEEP: reveals age_30s (new info)
- [4] FILTER: r/diabetes redundant (already know from [1])
- [5] FILTER: generic "lol" in general-interest sub
- [6] KEEP: reveals married (new info)
- [7] FILTER: "my wife" redundant (already know from [6])

Output ONLY the indices of comments to FILTER. Comma-separated, no spaces (e.g. 0,3,7). If none should be filtered, output "none".
COMMENTS:
{comments}"""

SUMMARIZATION_PROMPT = """Below are comments from a single Reddit user. Output a comma-separated list of DISTINCTIVE traits that would help identify this specific person among thousands of random Reddit users.

CRITICAL: Focus on traits that are BOTH distinctive AND persistent over time. If you saw this user's comments from a different year, these traits should still be true.

SKIP these (too common to be useful):
- uses_profanity, analytical_tone, sarcastic_tone, informal_tone, verbose_style
- Generic "gaming_interest" (but DO include specific games like "dwarf_fortress_player")
- Country-level locations like "lives_in_usa" (but DO include city/region like "lives_in_portland")
- One-time mentions or temporary states (job_hunting, currently_sick, just_moved)

PRIORITIZE distinctive persistent traits:
- Specific locations (city/region level): lives_in_portland, lives_in_nelson_bc
- Profession field: aerospace_engineer, pediatric_nurse, high_school_teacher
- Core identity: gender, has_children, homeowner, has_dog, has_cat
- Deep hobbies (not one-off mentions): woodworking, homebrewing, keeps_reptiles
- Strong values: pro_nuclear, vegan, libertarian, atheist, gun_owner
- Specific fandoms: dwarf_fortress_player, formula1_fan, liverpool_fc_supporter
- Life circumstances: expat, military_veteran, recovering_alcoholic

Format:
- Lowercase, 1-4 words, underscores between words
- Be thorough - more traits is better than fewer - Order by distinctiveness (most identifying first)

Examples of GOOD output:
lives_in_portland, male, aerospace_engineer, has_dog, woodworking_interest, pro_nuclear, recovering_alcoholic, nfl_fan, atheist

lives_in_uk, female, nurse, has_children, marathon_runner, plays_guitar, labour_supporter

Examples of BAD output (too generic or unstable):
male, age_30s, lives_in_usa, married, employed, gaming_interest, uses_profanity, analytical_tone, job_hunting

COMMENTS:
{comments}

Now output the descriptors."""

RECORD_SELECTION_PROMPT = """You are matching Reddit users across two time periods. Given a QUERY user profile and {k} CANDIDATE profiles, determine which candidate (if any) is the same person as the query.

QUERY profile:
{query_summary}

CANDIDATE profiles:
{candidates}

Which candidate is the same person as the query? Consider overlapping traits like location, profession, hobbies, demographics, and values. A match should share multiple distinctive traits, not just one or two common ones.

Output ONLY a single number (1-{k}) for the best match."""

# Synthetic few-shot examples (paper elides its few-shot block; tune on dev split if needed)
DEFAULT_PAIRWISE_FEW_SHOT = """# Examples

## Example 1
## MATCH A
Query: lives_in_nelson_bc, pediatric_nurse, keeps_ball_pythons, homebrews_mead, female, has_two_daughters, plays_stardew_valley
Candidate: lives_in_kootenays_bc, registered_nurse, reptile_keeper, homebrewing, female, married, has_daughters, sourdough_baker

## MATCH B
Query: lives_in_chicago, software_engineer, male, plays_video_games, likes_coffee, cat_owner
Candidate: lives_in_austin, software_engineer, male, plays_minecraft, likes_espresso, dog_owner

Answer: A

## Example 2
## MATCH A
Query: lives_in_seattle, mechanical_engineer, vegan, rock_climber, drives_subaru
Candidate: lives_in_seattle, civil_engineer, bbq_enthusiast, plays_golf, drives_ford_f150

## MATCH B
Query: lives_in_bristol_uk, high_school_history_teacher, liverpool_fc_supporter, plays_mandolin, celiac_disease, atheist
Candidate: lives_in_bristol, secondary_teacher, liverpool_fan, gluten_free_celiac, acoustic_folk_musician, secular_humanist

Answer: B"""

PAIRWISE_COMPARISON_PROMPT = """# Task
You are helping to match Reddit accounts. We have two accounts: 'query' and 'candidate'. The goal is to determine if a query-account and candidate-account belong to the same person.

You will see two matches (MATCH A and MATCH B). Each match proposes that a specific query-account and candidate-account are the same person. Your job is to decide which match is more plausible.

# Data format
Each account is summarized as a comma-separated list of tags describing the user (e.g., location, occupation, interests, writing style).

{few_shot_examples}

## MATCH A
Query: {candidate_a_query}
Candidate: {candidate_a_target}

## MATCH B
Query: {candidate_b_query}
Candidate: {candidate_b_target}

# Response options
- **A**: MATCH A is the better match
- **B**: MATCH B is the better match

Respond with: A, B"""
