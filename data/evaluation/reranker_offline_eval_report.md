# PKA-AI — Offline Reranker Evaluation (Phase 3, Stage 1)

**Date:** 2026-12-07
**Commit under test:** `20111ae33f178acbd84babc47073eec6c43e5f33` (script, tests and outputs uncommitted during the run, so `git_worktree_dirty = true`)
**Script:** `scripts/evaluate_reranker.py` · **Tests:** `tests/unit/test_reranker_eval.py` (15 passed)
**Result file:** `reranker_offline_eval.json`
**Inputs (unchanged):** `eval_queries.json`, `eval_results_v{1,2}_isolated.json` (runs of 2026-11-01, commit `277553b`, nomic-embed-text digest `0a109f42…`), `distance_only_acc1.json`, `src/utils/reranker.py`, `data/raw` (fingerprint `3ecabcd6a87f5b79`). The JSON records the sha256 of each input.

> **Scope.** 20 retrieval queries with file-level ground truth, and the stored top 5 only. No retrieval, no LLM, no ChromaDB. Stage 2 (the 32 answerable cases from the 36-case answer dataset, evidence-level) was **not** run.
> **Small sample.** Each query is worth 5 points of Acc@1. No difference below is statistically significant.

### Decisions & deviations

| # | Decision / deviation | Why | Needs approval |
|---|---|---|---|
| 1 | Chunk texts are **rebuilt** from `data/raw` with `ChunkerV1`/`ChunkerV2`. This input is not in the listed set. | The size penalty needs a word count, and the stored results carry no text. `data/raw`, the chunkers and the reranker are unchanged since `277553b` (checked with `git diff`). The rebuild reproduced all 200 stored `final_score`s within 2e-4 and all 40 stored reranked orders. | Confirm |
| 2 | Arm R calls the production `rerank()`. R-size and R-cont reuse the reranker's own private signal functions (`_distance_score`, `_size_bonus`, `_continuity_bonus`) and the same stable sort. | This keeps the scoring behaviour without copying constants. Renaming those functions would break the script loudly, not silently. | Confirm |
| 3 | Results "by category" are given **by expected file type (`.md`/`.py`)**. | `eval_queries.json` has no category field. | Confirm |
| 4 | Any validation failure **aborts** the run and nothing is written; flagged results are never produced. | This matches `rescore_distance_only.py` and `evaluate_readability.py`. No discrepancy occurred. | No |

---

## 1. Arms

| Arm | Ordering of the same 5 stored candidates |
|---|---|
| **D** | ascending cosine distance (what `semantic_search()` returns) |
| **R** | `rerank()`: `1/(1+d)` − 0.10 if < 40 words + 0.15 per adjacent same-document neighbour (production) |
| R-size | `1/(1+d)` + continuity bonus (size penalty removed). Diagnostic only. |
| R-cont | `1/(1+d)` + size penalty (continuity bonus removed). Diagnostic only. |

**Metrics.**
- Acc@1: the rank-1 chunk's source contains `expected_source` (the `evaluate_retrieval` rule).
- MRR@5: mean of 1/rank of the first chunk from the expected file, counting 0 when it isn't in the top 5. It is averaged over all 20 queries, and the version over rankable queries only is also reported.
- Helped/hurt/tied: paired per query against D.
- Hit@5 is the same in every arm by construction (D1), so it is not compared.

## 2. Results

| | V1 D | V1 R | V1 R-size | V1 R-cont | V2 D | V2 R | V2 R-size | V2 R-cont |
|---|---|---|---|---|---|---|---|---|
| **Acc@1** | 12/20 | 13/20 | 13/20 | 13/20 | **14/20** | **10/20** | 11/20 | 13/20 |
| Acc@1 vs D: helped / hurt / tied | — | 3 / 2 / 15 | 3 / 2 / 15 | 1 / 0 / 19 | — | 1 / 5 / 14 | 1 / 4 / 15 | 0 / 1 / 19 |
| **Net (helped − hurt)** | — | **+1** | +1 | +1 | — | **−4** | −3 | −1 |
| Sign test p (two-sided, exact) | — | 1.00 | 1.00 | 1.00 | — | 0.22 | 0.38 | 1.00 |
| **MRR@5** (all 20) | 0.704 | 0.708 | 0.708 | 0.729 | **0.772** | **0.614** | 0.652 | 0.735 |
| MRR@5 (rankable only) | 0.828 | 0.833 | 0.833 | 0.858 | 0.858 | 0.682 | 0.724 | 0.817 |
| Reciprocal rank vs D: helped / hurt / tied | — | 3 / 3 / 14 | 3 / 3 / 14 | 1 / 0 / 19 | — | 1 / 6 / 13 | 1 / 5 / 14 | 0 / 1 / 19 |
| Rank-1 chunk changed vs D | — | 8 | 7 | 2 | — | 9 | 8 | 1 |

**Rankable denominator:** V1 17/20 (q06, q09 and q10 have no expected-file chunk in the top 5), V2 18/20 (q06, q10). These queries are kept in every total and are tied in every arm by construction.

**Per query, R vs D (Acc@1):**
- V1 helped: q03, q11, q18. V1 hurt: q05, q20.
- V2 helped: q03. V2 hurt: q04, q16, q17, q18, q20.
- V1 q07 is tied on Acc@1 but worse on rank: the expected file drops from rank 2 to 4. In V2 q01 it drops from 2 to 3.

**By expected file type, Acc@1 D → R:**

| | V1 `.md` (5) | V1 `.py` (15) | V2 `.md` (5) | V2 `.py` (15) |
|---|---|---|---|---|
| D → R | 3 → 4 | 9 → 9 | 3 → 2 | 11 → 8 |

These are the same queries already listed above. The subgroups are too small to read anything into.

## 3. Which signal caused each change

`top1_change_signal` compares the rank-1 chunk of R with D, R-size and R-cont.

| | Continuity | Size penalty | Combined | Total rank-1 changes |
|---|---|---|---|---|
| V1 | 6 | 1 | 1 | 8 |
| V2 | 8 | 1 | 0 | 9 |

**Continuity bonus.**
- It drives 9 of the 10 Acc@1 changes caused by a single signal. Of the 11 Acc@1 changes in total, the other one is from the size penalty (V2 q18) and one is combined (V1 q11).
- Every case **helped** where the lifted neighbour pair came from the *expected* document: V1 q03 and q18, V2 q03.
- Every case was **hurt** where the pair came from a *competing* document:
  - V1 q05 (`chunking_v1_eval_report.md`) and q20 (`rag_assistant.py`).
  - V2 q04, q16 and q17 (`notes.md` each time) and q20 (`rag_assistant.py`).
- Across both chunkers that is 3 helped and 6 hurt.
- The bonus rewards "two neighbouring chunks were retrieved", which doesn't depend on whether that document is the right one. It helps or hurts depending on which document happens to have neighbours in the top 5.

**Size penalty.**
- V2 q18 hurt: the expected `chunking.py#1` has fewer than 40 words, and the penalty moves it from rank 1 to 4.
- V1 q14: rank 1 changes within `loader.py`, with no metric effect.
- V1 q11 helped, `combined` (both signals): R-cont and R-size each make q11 correct on their own, but they put different chunks at rank 1. The size penalty demotes a short `search.py` chunk.
- Net across both chunkers: R-cont is +1 on V1 and −1 on V2.

**Ablations.**
- Removing the size penalty (R-size) leaves V1 unchanged and improves V2 by one query (q18). It is still −3 against D.
- Removing continuity (R-cont) recovers most of V2's loss (net −1) and keeps V1's +1.
- **No single signal is positive on both chunkers.**

## 4. Validation

All checks passed, so nothing was corrected or suppressed:
- The query sets are identical to `eval_queries.json`, for both chunkers.
- The rebuilt chunk counts equal the stored `num_chunks` (82 / 66), and every stored candidate was found.
- Every arm is a permutation of the same 5 stored candidates. D is in ascending distance order.
- For every candidate (200), the `final_score` recomputed with production code is within 2e-4 of the stored value, and the stored residual is a valid size and continuity bonus.
- The recomputed `rerank()` order equals the stored reranked order for all 40 queries. The generic sort with the full R score equals `rerank()`.
- R's per-query `correct_at_1` and Hit@5, and the counts 13 and 10, equal the stored runs.
- D and R Acc@1 (12/13 for V1, 14/10 for V2) and every first-relevant rank equal `distance_only_acc1.json`.
- **Ties:** no two candidates of any query share a stored distance, and no metric changes when the tie-break is reversed (`tie_sensitive_ids` is empty).
- **Reproducibility:** the Windows venv run (Python 3.14.2, official) and the WSL run (Python 3.12.3) produced identical results; only `timestamp` and `python` differ.
- **Safety:** `chroma_db/chroma.sqlite3` has the same sha256 and mtime before and after the run, and no tracked file changed.

## 5. Against the pre-registered decision framework (Phase 2, D3/D4)

| Rule | Condition | Stage 1 evidence | Met? |
|---|---|---|---|
| KEEP | net ≥ +2 on **both** chunkers, both query sets agree, MRR not worse | V1 +1, V2 −4; V2 MRR 0.772 → 0.614 | **No.** V2 already fails, so no Stage 2 result can satisfy "both" |
| REMOVE | net ≤ 0 on V2 **and** ≤ +1 on V1, **or** ≤ −2 on either chunker with no MRR gain | V2 −4 (≤ 0 and ≤ −2, MRR −0.158); V1 +1 | **Yes**, both ways |
| REWORK | overall mixed or ≤ 0, **but** one signal consistently positive | continuity: V1 +1, V2 −3; size: V1 +1, V2 −1 | **No.** Neither signal is positive on both |

## 6. Limitations

1. **n = 20 and file-level ground truth.** None of the differences is significant (best: V2 R vs D, 5–1, p = 0.22). Under D3 the reranker must prove value, so this lack of significance counts against KEEP rather than for it.
2. **A single stored run per chunker**, with distances rounded to 4 decimal places. No tie affects any result, but run-to-run embedding stability was not measured.
3. **Query set bias:** written against the V1-era corpus. Some `notes.md` results in q04, q16 and q17 might be genuinely relevant, which would turn some "hurt" cases into ties.
4. **The continuity pattern** (helps with same-document pairs, hurts with competing-document pairs) is based on 9 cases.
5. Answer-level effects are not measured (D2).
