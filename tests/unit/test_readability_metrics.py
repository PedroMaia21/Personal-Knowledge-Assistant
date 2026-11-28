"""
Unit tests for the pure metric functions in scripts/evaluate_readability.py
(Phase A1 boundary classification, Phase A2 evidence spread).

No ChromaDB, no Ollama, no file I/O beyond the module import.
"""

import pytest

from scripts.evaluate_readability import (
    AMBIGUOUS,
    BAD,
    GOOD,
    classify_end,
    classify_start,
    clean_metrics,
    fence_regions,
    locate_chunks,
    min_cover,
    quote_options,
    triple_quote_regions,
    uncovered_non_whitespace,
    validate_dataset,
)
from src.ingestion.chunking import ChunkerV1


def start_of(text: str, marker: str = "§", ftype: str = "md"):
    """Classifies a chunk start at the position of `marker` (removed from text)."""
    pos = text.index(marker)
    return classify_start(text.replace(marker, ""), pos, ftype)


def end_of(text: str, marker: str = "§", ftype: str = "md"):
    pos = text.index(marker)
    return classify_end(text.replace(marker, ""), pos, ftype)


# ── Document edges ──────────────────────────────────────────

def test_document_edges_are_good():
    text = "  Hello world.\n"
    assert classify_start(text, 0, "md") == (GOOD, "document_start")
    assert classify_end(text, len(text), "md") == (GOOD, "document_end")
    assert classify_end(text, len(text) - 1, "md") == (GOOD, "document_end")


# ── Mid-word / mid-token ────────────────────────────────────

def test_mid_word_start_and_end():
    text = "The overlap is insufficient here."
    assert start_of("The over§lap is insufficient here.") == (BAD, "mid_word")
    assert end_of("The over§lap is insufficient here.") == (BAD, "mid_word")
    assert text  # sanity: marker helper strips only the marker


def test_number_split_is_mid_word():
    assert start_of("Size 5§00 produced too many fragments.") == (BAD, "mid_word")


def test_mid_token_punctuation_cut():
    assert start_of("call os.§path.join now.") == (BAD, "mid_token")
    assert end_of("call os§.path.join now.") == (BAD, "mid_token")


# ── Sentences and lines ─────────────────────────────────────

def test_sentence_boundary_mid_line_is_good():
    assert start_of("First sentence. §Second sentence.") == (GOOD, "mid_line_sentence_start")
    assert end_of("First sentence.§ Second sentence.") == (GOOD, "mid_line_sentence_end")


def test_mid_line_without_terminator_is_bad():
    assert start_of("a database, or an §API now.") == (BAD, "mid_line")
    assert end_of("a database, or an API. Each§ document is loaded.") == (BAD, "mid_line")


def test_terminator_then_lowercase_is_ambiguous():
    # Abbreviations such as "e.g." make this unreliable.
    assert start_of("Use a metric, e.g. §the cosine one.") == (AMBIGUOUS, "mid_line_after_terminator_lowercase")
    assert end_of("Use a metric, e.g.§ the cosine one.") == (AMBIGUOUS, "mid_line_terminator_then_lowercase")


def test_paragraph_boundary_is_good():
    text = "First paragraph ends here.\n\n§Second paragraph starts."
    assert start_of(text) == (GOOD, "paragraph_start")
    assert end_of("First paragraph ends here.§\n\nSecond paragraph starts.") == (GOOD, "paragraph_end")


def test_line_break_after_sentence_end_is_good_without_blank_line():
    assert start_of("Capture everything.\n§Review it weekly.") == (GOOD, "line_after_sentence_end")
    assert end_of("Capture everything.§\nReview it weekly.") == (GOOD, "line_at_sentence_end")


def test_wrapped_line_without_punctuation_is_ambiguous_not_bad():
    # Missing terminal punctuation alone must not count as damage.
    assert start_of("The splitter cuts straight\n§through the fences.") == (AMBIGUOUS, "wrapped_line_continuation")
    assert end_of("The splitter cuts straight§\nthrough the fences.") == (AMBIGUOUS, "wrapped_line_continues")


def test_lowercase_paragraph_start_is_not_bad():
    assert start_of("Done.\n\n§nomic-embed-text produces vectors.") == (GOOD, "paragraph_start")


def test_structural_line_starts_are_good():
    assert start_of("Steps\n§- first item") == (GOOD, "structural_line_start")
    assert end_of("- first item§\n- second item") == (GOOD, "before_structural_line")


def test_lead_in_separated_from_list_is_ambiguous():
    assert end_of("Must:§\n\n- Store embeddings") == (AMBIGUOUS, "lead_in_separated_from_content")


def test_table_rows_split_is_ambiguous():
    assert end_of("| a | b |\n|---|---|\n| 1 | 2 |§\n| 3 | 4 |") == (AMBIGUOUS, "table_rows_split")


# ── Headings ────────────────────────────────────────────────

def test_heading_separated_from_body():
    assert end_of("Intro text.\n\n## Overlap Strategy§\n\nThe V1 evaluation revealed it.") == \
        (BAD, "heading_separated_from_body")
    assert start_of("Intro text.\n\n## Overlap Strategy\n\n§The V1 evaluation revealed it.") == \
        (BAD, "body_separated_from_heading")


def test_heading_separated_from_deeper_subheading():
    assert end_of("## Design Principles§\n\n### Principle 1\n\nBody.") == (BAD, "heading_separated_from_body")
    assert start_of("## Design Principles\n\n§### Principle 1\n\nBody.") == (BAD, "body_separated_from_heading")


def test_empty_section_heading_before_same_level_heading_is_good():
    assert end_of("Body.\n\n## Empty Section§\n\n## Next Section\n\nText.") == (GOOD, "paragraph_end")
    assert start_of("## Empty Section\n\n§## Next Section\n\nText.") == (GOOD, "paragraph_start")


def test_heading_starting_a_chunk_is_good():
    assert start_of("Previous section ends.\n\n§## New Section\n\nBody.") == (GOOD, "paragraph_start")


# ── Code fences ─────────────────────────────────────────────

FENCED = "Intro.\n\n```python\nx = 1\ny = 2\n```\n\nAfter."


def test_fence_regions():
    (a, b), = fence_regions(FENCED)
    assert FENCED[a:].startswith("```python") and FENCED[:b].endswith("```")
    assert fence_regions("```\nnever closed") == [(0, len("```\nnever closed"))]
    assert fence_regions("````\n```\n````") == [(0, 13)]   # shorter fence does not close


def test_boundary_inside_code_fence_is_bad():
    inside = FENCED.index("y = 2")
    assert classify_start(FENCED, inside, "md") == (BAD, "starts_inside_code_fence")
    assert classify_end(FENCED, inside - 1, "md") == (BAD, "ends_inside_code_fence")
    # Ending right after the opening fence line leaves the fence unclosed.
    assert classify_end(FENCED, FENCED.index("x = 1") - 1, "md") == (BAD, "ends_inside_code_fence")


def test_boundary_at_fence_edges_is_not_fence_damage():
    open_at = FENCED.index("```python")
    close_end = FENCED.rindex("```") + 3
    assert classify_start(FENCED, open_at, "md") == (GOOD, "paragraph_start")
    assert classify_end(FENCED, close_end, "md") == (GOOD, "paragraph_end")


def test_fences_are_ignored_in_python_files():
    assert fence_regions("x = 1") == []
    text = 'x = """\n```\n"""\ny = 2\n'
    assert classify_start(text, text.index("y = 2"), "py")[1] != "starts_inside_code_fence"


# ── Python structure ────────────────────────────────────────

PY = (
    "import os\n"
    "\n"
    "def f(a,\n"
    "      b):\n"
    "    x = a\n"
    "    return x\n"
    "\n"
    "\n"
    "# ── Section banner ──\n"
    "\n"
    "def g():\n"
    '    """\n'
    "    Docstring paragraph one.\n"
    "\n"
    "    Args:\n"
    "        none\n"
    '    """\n'
    "    return 1\n"
)


def at(s: str) -> int:
    return PY.index(s)


def test_top_level_statement_boundary_is_good():
    assert classify_start(PY, at("def f"), "py") == (GOOD, "top_level_statement")
    assert classify_end(PY, at("import os") + len("import os"), "py") == (GOOD, "before_top_level_statement")


def test_open_bracket_continuation_is_bad():
    assert classify_start(PY, at("      b):"), "py") == (BAD, "mid_statement")
    assert classify_end(PY, at("def f(a,") + len("def f(a,"), "py") == (BAD, "mid_statement")


def test_block_header_separated_from_body_is_bad():
    assert classify_end(PY, at("      b):") + len("      b):"), "py") == (BAD, "header_separated_from_body")
    assert classify_start(PY, at("    x = a"), "py") == (BAD, "block_body_separated_from_header")


def test_inside_indented_block_is_ambiguous():
    assert classify_start(PY, at("    return x"), "py") == (AMBIGUOUS, "inside_code_block")
    assert classify_end(PY, at("    x = a") + len("    x = a"), "py") == (AMBIGUOUS, "inside_code_block")


def test_comment_banner_separated_from_code_is_ambiguous():
    banner_end = at("# ── Section banner ──") + len("# ── Section banner ──")
    assert classify_end(PY, banner_end, "py") == (AMBIGUOUS, "comment_separated_from_following_code")
    assert classify_start(PY, at("def g"), "py") == (AMBIGUOUS, "code_separated_from_preceding_comment")


def test_docstring_boundary_is_capped_at_ambiguous():
    assert len(triple_quote_regions(PY)) == 1
    start = classify_start(PY, at("    Args:"), "py")
    assert start == (AMBIGUOUS, "inside_string_literal:paragraph_start")
    end = classify_end(PY, at("    Docstring paragraph one.") + len("    Docstring paragraph one."), "py")
    assert end == (AMBIGUOUS, "inside_string_literal:paragraph_end")


def test_mid_word_in_python_is_bad():
    assert classify_end(PY, at("return x") + 3, "py") == (BAD, "mid_word")


def test_python_word_endings_are_not_continuations():
    text = "def f():\n    raise error\n\nx = 1\n"
    assert classify_end(text, text.index("raise error") + len("raise error"), "py")[0] != BAD


# ── Clean-chunk metric ──────────────────────────────────────

def test_clean_metrics_strict_and_lenient():
    starts = [GOOD, GOOD, AMBIGUOUS, BAD]
    ends   = [GOOD, AMBIGUOUS, GOOD, GOOD]
    m = clean_metrics(starts, ends)
    assert m["clean_strict"]["count"] == 1
    assert m["clean_lenient"]["count"] == 3
    assert m["any_bad"]["count"] == 1
    assert m["clean_strict"]["pct"] == 25.0


# ── Chunk location ──────────────────────────────────────────

def test_locate_chunks_with_overlap_matches_chunker_v1():
    text = ("word " * 500).strip()
    chunker = ChunkerV1()
    chunks = [c["text"] for c in chunker.chunk_document(text)]
    spans = locate_chunks(text, chunks, chunker.overlap)
    step = chunker.chunk_size - chunker.overlap
    assert [s for s, _ in spans] == [i * step for i in range(len(chunks))]
    assert uncovered_non_whitespace(text, spans) == 0


def test_locate_chunks_does_not_match_earlier_occurrence():
    text = "ab\n\nx\n\nab"
    assert locate_chunks(text, ["ab", "x", "ab"], overlap=0) == [(0, 2), (4, 5), (7, 9)]


def test_locate_chunks_raises_on_unknown_chunk():
    with pytest.raises(ValueError):
        locate_chunks("abc", ["zzz"], overlap=0)


def test_uncovered_ignores_inter_chunk_whitespace():
    text = "alpha\n\nbeta"
    assert uncovered_non_whitespace(text, [(0, 5), (7, 11)]) == 0
    assert uncovered_non_whitespace(text, [(0, 5)]) == 4


# ── Evidence spread ─────────────────────────────────────────

DOC = "aaaa bbbb cccc dddd eeee"
#      0    5    10   15   20


def test_quote_in_one_chunk():
    spans = [(0, 9), (10, 24)]
    q = quote_options(DOC, "cccc dddd", spans)
    assert q == {"status": "contained", "occurrences": 1, "options": [[1]]}


def test_quote_in_overlap_region_has_both_chunks_as_options():
    spans = [(0, 14), (10, 24)]             # overlap covers "cccc"
    q = quote_options(DOC, "cccc", spans)
    assert q["status"] == "contained" and q["options"] == [[0], [1]]


def test_quote_occurring_twice_in_source():
    doc = "alpha beta\n\ngamma\n\nalpha beta"
    spans = [(0, 10), (12, 17), (19, 29)]
    q = quote_options(doc, "alpha beta", spans)
    assert q["occurrences"] == 2 and q["options"] == [[0], [2]]


def test_missing_quote():
    q = quote_options(DOC, "zzzz", [(0, 24)])
    assert q == {"status": "missing", "occurrences": 0, "options": []}


def test_quote_crossing_chunk_boundary_straddles():
    spans = [(0, 12), (12, 24)]             # cut inside "cccc"
    q = quote_options(DOC, "bbbb cccc", spans)
    assert q["status"] == "straddles" and q["options"] == [[0, 1]]


def test_straddle_across_dropped_whitespace():
    doc = "first part.\n\nsecond part."
    spans = [(0, 11), (13, 25)]             # V2-style: blank line between chunks
    q = quote_options(doc, "part.\n\nsecond", spans)
    assert q["status"] == "straddles" and q["options"] == [[0, 1]]


def test_min_cover_single_chunk_covers_several_quotes():
    assert min_cover([[[("f", 0)]], [[("f", 0)]]]) == (1, [("f", 0)])


def test_min_cover_needs_two_chunks():
    assert min_cover([[[("f", 0)]], [[("f", 1)]]]) == (2, [("f", 0), ("f", 1)])


def test_min_cover_prefers_shared_overlap_chunk():
    # Quote A is in chunks 0 or 1 (overlap); quote B in 1 or 2. Chunk 1 covers both.
    a = [[("f", 0)], [("f", 1)]]
    b = [[("f", 1)], [("f", 2)]]
    assert min_cover([a, b]) == (1, [("f", 1)])


def test_min_cover_is_exact_not_greedy():
    # Greedy-by-frequency would take x first and still need two more.
    q1 = [[("f", 0)], [("f", 9)]]
    q2 = [[("f", 1)], [("f", 9)]]
    q3 = [[("f", 0)]]
    q4 = [[("f", 1)]]
    assert min_cover([q1, q2, q3, q4]) == (2, [("f", 0), ("f", 1)])


def test_min_cover_with_straddle_option_set():
    straddle = [[("f", 0), ("f", 1)]]
    other = [[("f", 1)]]
    assert min_cover([straddle, other]) == (2, [("f", 0), ("f", 1)])


def test_min_cover_across_sources():
    assert min_cover([[[("a.md", 0)]], [[("b.py", 0)]]])[0] == 2


def test_min_cover_no_quotes():
    assert min_cover([]) is None


# ── Dataset validation ──────────────────────────────────────

def case(**kw):
    base = {"id": "a01", "query": "q", "category": "direct_fact", "expected_behavior": "answer",
            "evidence": [{"source": "n.md", "quote": "hello"}], "relevant_sources": ["n.md"]}
    base.update(kw)
    return base


def test_validate_dataset_accepts_valid():
    validate_dataset([case(), case(id="a02", expected_behavior="abstain", evidence=[],
                                   relevant_sources=[])], {"n.md": "hello world"})


@pytest.mark.parametrize("bad, msg", [
    (case(evidence=[{"source": "n.md", "quote": "absent"}]), "quote not found"),
    (case(evidence=[{"source": "x.md", "quote": "hello"}], relevant_sources=["x.md"]), "not in"),
    (case(relevant_sources=["other.md"]), "relevant_sources"),
    (case(evidence=[]), "no evidence"),
    (case(expected_behavior="abstain"), "abstain case has evidence"),
    (case(evidence=[{"source": "n.md"}]), "malformed"),
])
def test_validate_dataset_rejects(bad, msg):
    with pytest.raises(ValueError, match=msg):
        validate_dataset([bad], {"n.md": "hello world"})
