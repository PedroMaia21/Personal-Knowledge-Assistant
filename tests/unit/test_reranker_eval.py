"""
Unit tests for the pure functions in scripts/evaluate_reranker.py
(Phase 3 Stage 1, offline reranker evaluation).

No ChromaDB, no Ollama, no file I/O beyond the module import.
"""

import pytest

from scripts.evaluate_reranker import (
    allowed_residuals,
    attribute,
    basename,
    compare,
    compare_rr,
    distance_ties,
    evaluate_query,
    first_rank,
    input_order,
    rank_arm,
    rank_with,
    reciprocal_rank,
    score_fn,
    sign_test_p,
    summarize,
    query_record,
)
from src.utils import reranker as rr

LONG = "word " * 50          # >= MIN_WORDS: no size penalty
SHORT = "word " * 5          # <  MIN_WORDS: size penalty


def chunk(src, idx, dist, text=LONG):
    return {"id": f"{src}#{idx}", "text": text,
            "metadata": {"source": src, "chunk_index": idx}, "distance": dist}


def ids(chunks):
    return [c["id"] for c in chunks]


# ── Basic helpers ───────────────────────────────────────────

def test_basename_handles_windows_and_posix_paths():
    assert basename("data\\raw\\query.py") == "query.py"
    assert basename("data/raw/query.py") == "query.py"
    assert basename("query.py") == "query.py"


def test_first_rank_and_reciprocal_rank():
    cs = [chunk("a.md", 0, 0.1), chunk("b.py", 0, 0.2)]
    assert first_rank(cs, "b.py") == 2 and reciprocal_rank(2) == 0.5
    assert first_rank(cs, "c.md") is None and reciprocal_rank(None) == 0.0


def test_compare_paired_outcomes():
    assert compare(False, True) == "helped"
    assert compare(True, False) == "hurt"
    assert compare(True, True) == compare(False, False) == "tied"
    assert compare_rr(0.5, 1.0) == "helped" and compare_rr(1.0, 0.25) == "hurt"
    assert compare_rr(0.0, 0.0) == "tied"


def test_sign_test():
    assert sign_test_p(0, 0) is None
    assert sign_test_p(5, 1) == pytest.approx(0.2188, abs=1e-4)
    assert sign_test_p(3, 2) == 1.0
    assert sign_test_p(6, 0) == pytest.approx(0.0312, abs=1e-4)


def test_allowed_residuals_cover_size_and_continuity_combinations():
    res = allowed_residuals(5)
    for expected in (0.0, -0.10, 0.15, 0.05, 0.60, 0.50):
        assert any(abs(r - expected) < 1e-9 for r in res)


# ── Input order and ties ────────────────────────────────────

def test_input_order_is_ascending_distance_with_deterministic_ties():
    stored = [{"rank": 1, "distance": 0.30}, {"rank": 2, "distance": 0.20},
              {"rank": 3, "distance": 0.20}]
    assert [e["rank"] for e in input_order(stored)] == [2, 3, 1]
    assert [e["rank"] for e in input_order(stored, "reverse")] == [3, 2, 1]
    assert distance_ties(stored) == [[2, 3]]


# ── Arms ────────────────────────────────────────────────────

def test_rank_arm_D_sorts_by_distance():
    cs = [chunk("a.md", 0, 0.3), chunk("b.md", 0, 0.1), chunk("c.md", 0, 0.2)]
    assert ids(rank_arm("D", cs)) == ["b.md#0", "c.md#0", "a.md#0"]


def test_rank_arm_R_is_production_rerank():
    cs = [chunk("a.md", 0, 0.10), chunk("b.md", 0, 0.12), chunk("b.md", 1, 0.40)]
    assert ids(rank_arm("R", cs)) == ids(rr.rerank(cs))


def test_rank_with_full_score_equals_rerank():
    cs = [chunk("a.md", 0, 0.10, SHORT), chunk("b.md", 0, 0.12),
          chunk("b.md", 1, 0.40), chunk("c.py", 2, 0.15)]
    assert ids(rank_with(cs, score_fn("R"))) == ids(rr.rerank(cs))
    for c in cs:
        others = [o for o in cs if o is not c]
        assert score_fn("R")(c, others) == pytest.approx(rr.compute_score(c, others)["final_score"])


def test_continuity_lifts_neighbour_pair_and_ablation_removes_it():
    # a.md#0 is closest, but b.md#0/#1 are adjacent: each gets +0.15.
    cs = [chunk("a.md", 0, 0.10), chunk("b.md", 0, 0.15), chunk("b.md", 1, 0.20)]
    assert ids(rank_arm("R", cs))[0] == "b.md#0"
    assert ids(rank_arm("R-size", cs))[0] == "b.md#0"      # continuity kept
    assert ids(rank_arm("R-cont", cs))[0] == "a.md#0"      # continuity removed


def test_size_penalty_demotes_short_chunk_and_ablation_removes_it():
    cs = [chunk("a.py", 0, 0.10, SHORT), chunk("b.py", 0, 0.12)]
    assert ids(rank_arm("R", cs))[0] == "b.py#0"
    assert ids(rank_arm("R-cont", cs))[0] == "b.py#0"      # size kept
    assert ids(rank_arm("R-size", cs))[0] == "a.py#0"      # size removed


def test_equal_scores_keep_input_order():
    cs = [chunk("a.md", 0, 0.2), chunk("b.md", 0, 0.2)]
    for arm in ("D", "R", "R-size", "R-cont"):
        assert ids(rank_arm(arm, cs)) == ["a.md#0", "b.md#0"]
        assert ids(rank_arm(arm, cs[::-1])) == ["b.md#0", "a.md#0"]


# ── Attribution ─────────────────────────────────────────────

def test_attribute():
    assert attribute("d", "d", "x", "y") is None
    assert attribute("d", "r", "r", "d") == "continuity"
    assert attribute("d", "r", "d", "r") == "size_penalty"
    assert attribute("d", "r", "r", "r") == "either"
    assert attribute("d", "r", "d", "d") == "combined"


# ── End-to-end on a synthetic stored result ─────────────────

def stored_result(expected="a.md"):
    # Stored = reranked order. Distance order: a#0 (0.10), b#0 (0.15), b#1 (0.20).
    texts = {("a.md", 0): LONG, ("b.md", 0): LONG, ("b.md", 1): LONG}
    retrieved = [
        {"rank": 1, "source": "data\\raw\\b.md", "chunk_index": 0, "distance": 0.15,
         "final_score": round(1 / 1.15 + 0.15, 4)},
        {"rank": 2, "source": "data\\raw\\b.md", "chunk_index": 1, "distance": 0.20,
         "final_score": round(1 / 1.20 + 0.15, 4)},
        {"rank": 3, "source": "data\\raw\\a.md", "chunk_index": 0, "distance": 0.10,
         "final_score": round(1 / 1.10, 4)},
    ]
    result = {"id": "q1", "query": "?", "expected_source": expected,
              "retrieved": retrieved, "correct_at_1": False, "hit_in_topk": True}
    return result, texts


def test_evaluate_query_and_record():
    result, texts = stored_result()
    ev = evaluate_query(result, texts)
    assert ev["arms"]["D"]["correct_at_1"] is True
    assert ev["arms"]["R"]["correct_at_1"] is False
    assert ev["arms"]["R"]["first_relevant_rank"] == 3
    assert ev["arms"]["R"]["order"] == ["b.md#0", "b.md#1", "a.md#0"]
    rec = query_record(result, ev, evaluate_query(result, texts, "reverse"))
    assert rec["vs_D"]["R"] == {"acc1": "hurt", "rr": "hurt"}
    assert rec["vs_D"]["R-cont"] == {"acc1": "tied", "rr": "tied"}
    assert rec["top1_change_signal"] == "continuity"
    assert rec["rankable"] and not rec["tie_sensitive"]


def test_summary_counts_and_unrankable_denominator():
    r1, texts = stored_result("a.md")            # R hurt
    r2, _ = stored_result("zzz.md")              # no relevant candidate
    r2["id"] = "q2"
    recs = [query_record(r, evaluate_query(r, texts), evaluate_query(r, texts, "reverse"))
            for r in (r1, r2)]
    s = summarize(recs)
    assert s["queries"] == 2 and s["rankable_queries"] == 1 and s["unrankable_ids"] == ["q2"]
    assert s["arms"]["D"]["acc_at_1"] == {"count": 1, "of": 2}
    assert s["arms"]["R"]["acc1_vs_D"]["net"] == -1
    assert s["arms"]["R"]["acc1_vs_D"]["tied"] == 1        # unrankable query is tied
    assert s["arms"]["D"]["mrr_at_5"] == 0.5 and s["arms"]["D"]["mrr_at_5_rankable"] == 1.0
    assert s["top1_change_signal"] == {"continuity": 2}
