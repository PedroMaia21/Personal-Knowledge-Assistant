# config/chunking.py
# ─────────────────────────────────────────────────────────────
# Chunking strategy constants.
#
# Rule: never edit values here to "try something".
# Instead, add a new block (CHUNKER_V2_SIZE, etc.) and
# create a corresponding ChunkerV2 class in chunking.py.
# ─────────────────────────────────────────────────────────────

# ── V1 Baseline ──────────────────────────────────────────────
CHUNKER_V1_SIZE = 1000
CHUNKER_V1_OVERLAP = 100
CHUNKER_V1_VERSION = "v1"

# ── V2 Structure-aware ───────────────────────────────────────
# Starting values from chunking_v2.md (Open Question 1).
# Soft limit: preferred maximum; units are packed up to this size.
# Hard limit: absolute ceiling; no chunk ever exceeds it.
CHUNKER_V2_SOFT_LIMIT = 1200
CHUNKER_V2_HARD_LIMIT = 2000
CHUNKER_V2_VERSION = "v2"
# Section breaks (Level 1): a heading at or above this level (1 = H1)
# always starts a new chunk. 3 breaks at H1–H3; 0 disables section
# breaks, leaving only heading-to-body attachment.
CHUNKER_V2_SECTION_BREAK_LEVEL = 0
