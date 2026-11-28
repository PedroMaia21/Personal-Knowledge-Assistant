# PKA-AI — Boundary Readability & Evidence Spread: ChunkerV1 vs ChunkerV2

**Phase:** A1–A2 (offline, deterministic; no retrieval, no LLM)
**Evaluation date:** 2026-11-28
**Commit under test:** `66d444a0f37d4e797b3e45b420eddd7eac01c777` (the script, tests and outputs were uncommitted during the run, so `git_worktree_dirty = true`)
**Script:** `scripts/evaluate_readability.py` · **Tests:** `tests/unit/test_readability_metrics.py`
**Result file:** `readability_completeness_v1_v2.json`

> **This is a newly established baseline.** It is **not directly comparable** with the historical manual percentages in `chunking_v1_eval_report.md` (81% bad starts, 75% bad ends, 0% clean, 33% context splits). The original corpus (`doc_a/b/c`) and the exact manual process are unavailable, and the corpus, rules and query set all differ here.
>
> **Boundary readability is a structural proxy**, not a subjective writing-quality score.
> **Evidence spread is not retrieval recall** and **not generated-answer completeness**.
> **The dataset is small** (32 answerable cases, 15 of them touching `notes.md`) and may not represent the whole knowledge base.

### Decisions & deviations

| # | Decision / deviation | Why | Needs approval |
|---|---|---|---|
| 1 | Documents are read with `Path.read_text(encoding="utf-8")` (the same as `loader.load_file`), but `src.ingestion.loader` is **not imported**. | Importing the loader calls `logging.basicConfig(INFO)`. Its read rule is a single line and was replicated exactly. Its `rglob` order is unsorted, and this script sorts by relative path as required. | Confirm |
| 2 | Headline clean-chunk metric is **strict** (start GOOD **and** end GOOD; AMBIGUOUS counts as not clean). The **lenient** bound (no BAD boundary) is reported next to it. | Counting AMBIGUOUS as clean would overstate quality on boundaries the rules cannot vouch for. | Confirm |
| 3 | **Interior-boundary** counts (excluding document start/end) are reported alongside the all-boundary counts. They were added after the validation sample, as summary fields only. | Document edges are GOOD by construction. They make up every V1 GOOD verdict and most V2 `.py` ones, so all-boundary rates flatter files that fit in one chunk. Classifications were unchanged and the run was repeated. | Confirm |
| 4 | Missing evidence quotes **fail the run** (dataset validation). They are not recorded and skipped. | All 108 quotes are verbatim, per the dataset validator. A missing quote means the KB or the dataset changed. The pure function `quote_options` still returns `missing` (covered by unit tests). | Confirm |
| 5 | The 4 `abstain` cases are **excluded** from A2 and listed explicitly. | They have no evidence by design (`answer_eval_dataset.md` §2). | No |
| 6 | Python triple-quoted strings use the prose rules, **capped at AMBIGUOUS**. | The string detector is a heuristic, and a docstring split separates parts of one documentation unit. | Confirm |
| 7 | Rules were adjusted 3 times during development (§6). | Two systematic errors were found in the manual sample, and one gap was found by a unit test. | No (disclosed) |

---

## 1. Objective and scope

Compare ChunkerV1 and ChunkerV2 on the 17-file `data/raw` knowledge base along two **separate** dimensions:

1. **A1 — Boundary readability:** do chunks begin and end at structurally reasonable boundaries? This approximates `chunking_v2.md` Criterion 1.
2. **A2 — Evidence spread:** how many chunks are needed to contain all evidence for each answerable case in `answer_eval_dataset.json`? This approximates Criterion 2, "context splits".

**Out of scope:** retrieval, evidence recall (Phase A3), answer generation and grading, answer readability, LLM calls, any change to chunkers or retrieval, and `chroma_db/`. The two dimensions are **not combined** into a single score.

## 2. Methodology and definitions

### Pipeline

1. Every `.txt/.md/.py` file under `data/raw` is read with universal newlines (CRLF→LF) and sorted by relative path.
2. Each document is chunked by `ChunkerV1().chunk_document` and `ChunkerV2().chunk_document`. The chunkers are unchanged.
3. Chunk offsets are recovered with `locate_chunks`, which searches each chunk from (previous end − overlap). The run aborts if any chunk is not found, or if any non-whitespace character falls outside every chunk.
4. A1: `classify_start` and `classify_end` assign each boundary a verdict and a reason code. The context around each boundary (40 chars either side, marked `⟦|⟧`) is stored for audit.
5. A2: `quote_options` locates every evidence quote and lists the chunks that could cover it. `min_cover` finds the exact minimum chunk set per case.

### A1 verdicts

| Verdict | Meaning | Reason codes |
|---|---|---|
| **GOOD** | Local evidence that the boundary is clean | `document_start/end`, `paragraph_start/end`, `mid_line_sentence_start/end` (terminator then capital), `line_after_sentence_end`, `line_at_sentence_end`, `structural_line_start`, `before_structural_line` (heading, list, table, fence, rule, quote), `top_level_statement`, `before_top_level_statement` (Python) |
| **BAD** | Objective structural damage | `mid_word` (both sides are word characters, so `5⟦|⟧00` counts), `mid_token` (both sides non-whitespace), `starts/ends_inside_code_fence`, `mid_line` (the line continues and the text before the cut has no sentence terminator), `heading_separated_from_body` / `body_separated_from_heading` (also a heading cut from a *deeper* sub-heading), `mid_statement` (Python line ending in an open bracket, comma, `\`, operator or `and/or/not/in/is`, or the next line starting with a closing bracket), `header_separated_from_body` / `block_body_separated_from_header` (code line ending in `:`, or a decorator) |
| **AMBIGUOUS** | Needs wider context | `wrapped_line_continuation` / `wrapped_line_continues` (line break with no blank line and no sentence end), `*_terminator_*_lowercase` (abbreviations such as "e.g."), `lead_in_separated_from_content` (e.g. `Must:` before a list), `table_rows_split`, `inside_code_block` (indented Python), `comment_separated_from_following_code` and its start-side counterpart (e.g. a `# ── Section ──` banner), `inside_string_literal:*` (Python docstrings) |

Design choices that keep the rules conservative:

- A missing terminal punctuation mark is **never** BAD on its own. Line wraps are AMBIGUOUS.
- A lowercase start is **never** BAD on its own. `paragraph_start` is GOOD whatever the case of the first letter.
- A same-level or higher-level heading after a heading is an empty section, so GOOD.
- Code fences apply only to `.md`. A boundary exactly at a fence's first or last character counts as outside it.
- The rules use their own regexes, not the chunker's private ones, so the chunker is not graded by its own definitions.

**Clean-chunk metrics:** `clean_strict` = start GOOD and end GOOD (headline). `clean_lenient` = neither boundary BAD (upper bound). `any_bad` = 1 − lenient.

### A2 evidence spread

- **Quote status:**
  - `contained`: some occurrence lies wholly inside one chunk. Every such chunk is an alternative "option" for covering it, which handles V1 overlap and repeated quotes.
  - `straddles`: found in the source but in no single chunk. The option is the minimal run of chunks spanning its non-whitespace characters, since V2 drops inter-chunk whitespace.
  - `missing`: not in the source.
- **`min_chunks`:** exact minimum number of chunks (across all sources of a case) such that every quote has at least one option inside the chosen set. Computed by brute force, smallest size first, so it is optimal, not greedy.
- **Subsets:**
  - `code_subset`: any evidence from a `.py` file (15 cases).
  - `code_only`: all evidence from `.py` files (9 cases).
  - `non_code`: the other 17 cases.

## 3. Chunker configurations and provenance

| | ChunkerV1 | ChunkerV2 |
|---|---|---|
| Parameters | chunk_size 1000, overlap 100 | soft 1200, hard 2000, overlap 0 |
| Chunks | **82** | **66** |
| Single-chunk documents | 3 | 6 |

| Provenance | Value |
|---|---|
| KB fingerprint | `3ecabcd6a87f5b79` (matches `answer_eval_dataset.md`); per-file hashes are in the JSON `knowledge_base.files` |
| Dataset | `answer_eval_dataset.json`, sha256 (LF) `263a97c9…2b22a44`, 36 cases, 32 answerable, 108 quotes |
| Interpreters | Windows venv Python 3.14.2 (official run); WSL Python 3.12.3 (cross-check) |
| External services | None. ChromaDB is not imported, and Ollama is not called. |

## 4. Boundary readability results (A1)

### All boundaries

| | V1 start | V1 end | V2 start | V2 end |
|---|---|---|---|---|
| GOOD | 17 (20.7%) | 18 (22.0%) | 41 (62.1%) | 39 (59.1%) |
| BAD | 62 (75.6%) | 62 (75.6%) | 12 (18.2%) | 12 (18.2%) |
| AMBIGUOUS | 3 (3.7%) | 2 (2.4%) | 13 (19.7%) | 15 (22.7%) |

| Clean-chunk metric | V1 (n=82) | V2 (n=66) |
|---|---|---|
| clean_strict (headline) | 3 (3.7%) | 25 (37.9%) |
| clean_lenient (upper bound) | 5 (6.1%) | 46 (69.7%) |
| any_bad | 77 (93.9%) | 20 (30.3%) |

### Interior boundaries only (document edges excluded)

| | V1 start (n=65) | V1 end (n=64) | V2 start (n=49) | V2 end (n=49) |
|---|---|---|---|---|
| GOOD | 0 (0%) | 0 (0%) | 24 (49.0%) | 22 (44.9%) |
| BAD | 62 (95.4%) | 62 (96.9%) | 12 (24.5%) | 12 (24.5%) |
| AMBIGUOUS | 3 (4.6%) | 2 (3.1%) | 13 (26.5%) | 15 (30.6%) |

**Every V1 GOOD verdict is a document edge.** No interior V1 cut was judged clean.

V1 has one more `document_end` than `document_start` in `.py`. Its fixed 900-character step can produce a final chunk that lies entirely inside the previous chunk's 100-character overlap, so the second-last chunk already reaches the end of the document.

### By file type

| | V1 `.md` (49) | V1 `.py` (33) | V2 `.md` (41) | V2 `.py` (25) |
|---|---|---|---|---|
| Start GOOD / BAD / AMB | 5 / 44 / 0 | 12 / 18 / 3 | 29 / 12 / 0 | 12 / 0 / 13 |
| End GOOD / BAD / AMB | 5 / 43 / 1 | 13 / 19 / 1 | 27 / 12 / 2 | 12 / 0 / 13 |
| clean_strict | 0 (0%) | 3 (9.1%) | 20 (48.8%) | 5 (20.0%) |
| clean_lenient | 1 (2.0%) | 4 (12.1%) | 21 (51.2%) | 25 (100%) |

### Where the BAD boundaries come from

- **V1** (start/end): `mid_word` 33/46, `mid_line` 21/9, `mid_token` 7/4, inside a code fence 1/1, heading split 0/2.
  - These are mechanical cuts by the fixed 1000/100 window, as described in `chunking_v1_eval_report.md`.
- **V2:** all 24 BAD boundaries are **heading/body separations in `.md`** (12 split points, each counted once as an end and once as a start).
  - Examples: `## Overlap Strategy⟦|⟧`, `### Findings Summary⟦|⟧` before a fenced block, `## Design Principles⟦|⟧` before `### Principle 1`.
  - V2 does not implement Level 1 heading splitting (see the `ChunkerV2` docstring). A heading is packed with the *preceding* paragraph whenever its own section doesn't fit.
  - V2 had **no** mid-word, mid-token, mid-line or code-fence damage anywhere.
- **V2 `.py`:** every interior boundary (13 per side) is AMBIGUOUS.
  - 7 split a docstring at a blank line, 5 fall inside an indented function body, and 1 separates a `# ── Core scoring ──` banner from the code below it.
  - The rules can confirm the absence of mechanical damage there (no BAD), but cannot vouch for those boundaries being clean.

## 5. Evidence-spread results (A2)

32 answerable cases. **Excluded:** a26, a27, a28 and a30 (`abstain`: no evidence by design).
**Quotes:** 108/108 `contained` for both chunkers. **0 straddling, 0 missing.**

| Min chunks | V1 all | V2 all | V1 code subset (15) | V2 code subset (15) | V1 code-only (9) | V2 code-only (9) | V1 non-code (17) | V2 non-code (17) |
|---|---|---|---|---|---|---|---|---|
| 1 | 15 (46.9%) | 16 (50.0%) | 4 (26.7%) | 6 (40.0%) | 4 (44.4%) | 6 (66.7%) | 11 (64.7%) | 10 (58.8%) |
| 2 | 10 | 10 | 6 | 4 | 3 | 1 | 4 | 6 |
| 3 | 6 | 5 | 4 | 4 | 1 | 1 | 2 | 1 |
| 4 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| **2 or more** | **17 (53.1%)** | **16 (50.0%)** | **11 (73.3%)** | **9 (60.0%)** | 5 (55.6%) | 3 (33.3%) | 6 (35.3%) | 7 (41.2%) |
| Mean | 1.78 | 1.72 | 2.13 | 2.00 | 1.89 | 1.67 | 1.47 | 1.47 |

### Paired per-case transitions (V1 → V2)

Unchanged: 1→1 ×14, 2→2 ×8, 3→3 ×5, 4→4 ×1. Changed (4 cases):

| Case | V1 → V2 | Reason |
|---|---|---|
| a12 (`query.py`) | 2 → 1 | V2 keeps the file in 2 chunks instead of 3 |
| a25 (`helpers.py`) | 2 → 1 | V2 keeps the file in 1 chunk |
| a18 (`chunking_v2.md`) | 3 → 2 | Two quotes that V1 splits across chunks 0 and 1 both fall in V2 chunk 0 |
| a13 (`notes.md`) | **1 → 2** | V2 splits the retrospective at the paragraph boundary between "What went wrong" (chunk 5) and "What to do differently" (chunk 6), a clean boundary that separates related evidence; V1's chunk 7 happened to hold all 6 quotes |

Many multi-chunk cases need several chunks because their evidence comes from several files (e.g. a31 uses 3 sources, so it needs at least 3 chunks). No chunker can reduce that. For cases with a single source, use the per-case records in the JSON.

## 6. Manual validation

**Method.**
- Strata: chunker × file type (`.md`, `.py`) × side (start, end) × verdict, excluding the trivial `document_start/end`.
- Up to 3 boundaries per stratum, sampled with fixed seeds. Small strata are taken in full.
- For each sampled boundary I read 160 characters of source on either side and judged it independently before comparing with the automated verdict.

| Round | Rules | Seed | Boundaries | Misclassified |
|---|---|---|---|---|
| 1 | Initial | 20261128 | 40 (V1 18, V2 22) | **2** (both GOOD that should not be) |
| 2 | After fixes 1–2 | 7 | 37 (V1 17, V2 20) | **0** |
| Total | | | 77 sampled, **65 distinct** (V1 `.md` 15 / `.py` 20, V2 `.md` 28 / `.py` 14 sampled) | |

**Errors found and rule changes:**

1. **Empty-section exception too broad.** In V1 `notes.md#8`, the chunk ends at `## Personal Goals & Habits⟦|⟧` followed by `### Current Active Goals`. The rule called this GOOD because a heading follows. Fix: a heading followed by a *deeper* heading counts as separated (BAD), while same-level or higher stays GOOD.
2. **Python section banners.** In V2 `reranker.py#0`, the chunk ends on `# ── Core scoring ──` while its `def` starts the next chunk. The rule called this GOOD (`before_top_level_statement`). Fix: a comment line separated from the following code is AMBIGUOUS, on both sides.
   - Fixes 1 and 2 changed **5** verdicts corpus-wide: V1 `notes.md#8` end, V2 `chunking_v2.md#0` end / `#1` start, and V2 `reranker.py#0` end / `#1` start. All 5 were inspected and are correct.
3. **Multi-line `def` headers** (found by a unit test, not the sample). `      b):` is indented deeper than its body, so the "body indented deeper than header" check missed it. Fix: a code line ending in `:` is always followed by its body, so the indent comparison was dropped. This changed **0** corpus verdicts.

**Correct classifications, examples:**
- `5⟦|⟧00`-style cuts → `mid_word`.
- `if⟦|⟧ not chunks:` → `mid_line`.
- `### Fenced code blocks⟦|⟧` before a fence → `heading_separated_from_body`.
- A V2 cut after a completed table, before `**Critical constraint:**` → `paragraph_end`.

**Borderline cases kept AMBIGUOUS on purpose:**
- `Must:⟦|⟧` followed by its list in the next chunk (`lead_in_separated_from_content`). Arguably BAD.
- Docstring splits between the description and `Args:`. Arguably GOOD.
- V1 `prompts.py#2`, which starts in the middle of a line's indentation (`      ⟦|⟧  chunk_index = …`). The indentation is broken but no token is cut.

**Residual error rate:** 0 of 37 in the final-rules sample. That is too small to give a tight bound; with 0 errors in 37, the 95% upper bound is about 8%.

## 7. V1/V2 comparison, by metric

- **Mechanical boundary damage** (mid-word, mid-token, mid-line, inside a fence): V1 has 62 such starts and 60 such ends. V2 has **0** on both sides.
- **Heading separation:** V1 2 ends; V2 12 split points (24 boundary verdicts). This is V2's only BAD category, and it comes from the missing Level 1 heading split.
- **clean_strict:** V1 3.7%, V2 37.9%. **clean_lenient:** V1 6.1%, V2 69.7%. Interior GOOD starts: V1 0%, V2 49.0%.
- **Rule coverage:** V2's AMBIGUOUS share is much larger (26–31% of interior boundaries, and 100% of `.py` interior boundaries). The rules cannot vouch for V2's code splits. V2's real clean rate lies somewhere between the strict and lenient figures.
- **Evidence spread, all cases:** cases needing 2+ chunks go from 17 (53.1%) to 16 (50.0%). That is a net 1-case difference (3 cases improved, 1 got worse) and is **within noise at n=32**.
- **Evidence spread, code subset:** 11 → 9 cases need 2+ chunks (73.3% → 60.0%). This is a 2-case difference among 15 and is also not conclusive.
- **Evidence spread, non-code:** 6 → 7 cases need 2+ chunks; a13 got worse.

**No overall winner is declared.** V2 clearly removes mechanical boundary damage on this corpus. Its effect on evidence spread is small and mixed.

## 8. Limitations

1. **New baseline, not comparable** with the historical 81/75/0/33% figures: different corpus, automated rather than manual rules, and different "context split" definitions (evidence quotes vs a manual per-query judgement).
2. **Structural proxy only.** The rules check local boundary structure, not coherence, topic completeness or prose quality.
3. **Heuristic parsers.** The fence and triple-quote detectors ignore delimiters inside comments and strings. Markdown detection covers common forms only (ATX headings, no setext headings).
4. **AMBIGUOUS is large for V2 `.py`** (100% of interior boundaries). Code-split quality is effectively unmeasured.
5. **Validation:** a single reviewer, the same person who wrote the rules. 65 distinct boundaries checked by hand.
6. **Evidence spread depends on the dataset:** 32 cases, a single author, 15 touching `notes.md`. Quotes are short (all single-line), so the metric measures how evidence is *distributed* across chunks, not whether surrounding context is preserved.
7. **Multi-source cases** have a floor equal to their number of source files, which dampens any chunker effect.
8. **V2 is incomplete relative to its specification** (no heading splitting, no overlap, no extended metadata). These results describe the current implementation.
9. **Not measured:** retrieval (whether the covering chunks are actually retrieved), answer quality, Criterion 4.

## 9. Follow-up recommendations

1. **Implement V2 Level 1 heading attachment**, i.e. never end a chunk on a heading. That would remove all 24 of V2's BAD boundaries. Re-run this script, plus `evaluate_chunkers.py` for Criterion 3, afterwards.
2. **Phase A3 (evidence recall@5):** use the per-case `min_cover` sets with isolated-store retrieval to see whether the covering chunks are retrieved. That would connect spread to retrieval failures.
3. **Reduce AMBIGUOUS for code:** consider an `ast`-based check of whether a `.py` chunk boundary falls between top-level definitions. It's in the standard library, so no new dependency. Agree the definition before adding it.
4. **Second-reviewer pass** on a fresh stratified sample, especially V2 `.py` and the borderline lead-in and docstring categories.
5. **Expand the dataset** as `answer_eval_dataset.md` §9 recommends (more non-`notes.md` and single-source multi-passage cases). Fix a13's `multi_chunk_synthesis` label or note; it fits in one V1 chunk.
6. Update the stale `README.md` "Known Limitations" entry that says ChunkerV2 is not implemented. This is a separate task.
