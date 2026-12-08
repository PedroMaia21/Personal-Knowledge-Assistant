import re

import pytest

from src.config.config_chunking import (
    CHUNKER_V2_SOFT_LIMIT,
    CHUNKER_V2_HARD_LIMIT,
    CHUNKER_V2_SECTION_BREAK_LEVEL,
)
from src.ingestion.chunking import (
    ChunkerV1,
    ChunkerV2,
    _segment,
    CODE_BLOCK,
    HEADING,
    LIST,
    PROSE,
    TABLE,
)


def make_chunker(soft: int, hard: int, section_break_level: int = None) -> ChunkerV2:
    """Small limits keep test inputs readable; production uses the config values."""
    chunker = ChunkerV2()
    chunker.soft_limit = soft
    chunker.hard_limit = hard
    if section_break_level is not None:
        chunker.section_break_level = section_break_level
    return chunker


def texts(chunks):
    return [chunk["text"] for chunk in chunks]


def non_whitespace(text: str) -> str:
    return "".join(text.split())


# ── Contract ────────────────────────────────────────────────

def test_defaults_come_from_config():
    chunker = ChunkerV2()
    assert chunker.soft_limit == CHUNKER_V2_SOFT_LIMIT
    assert chunker.hard_limit == CHUNKER_V2_HARD_LIMIT
    assert chunker.version == "v2"


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t\n"])
def test_empty_or_whitespace_text_returns_no_chunks(text):
    assert ChunkerV2().chunk_document(text) == []


def test_output_shape_matches_v1():
    text = "First paragraph.\n\nSecond paragraph."
    v1_chunk = ChunkerV1().chunk_document(text, source="doc.md")[0]
    chunks = make_chunker(soft=20, hard=40).chunk_document(text, source="doc.md")

    for index, chunk in enumerate(chunks):
        assert chunk.keys() == v1_chunk.keys()
        assert chunk["metadata"].keys() == v1_chunk["metadata"].keys()
        assert chunk["metadata"] == {
            "source": "doc.md",
            "chunk_index": index,
            "chunk_length": len(chunk["text"]),
            "chunker_version": "v2",
        }


def test_short_text_is_single_stripped_chunk():
    chunks = ChunkerV2().chunk_document("\n  Just one sentence.  \n")
    assert texts(chunks) == ["Just one sentence."]


# ── Level 2: paragraphs ─────────────────────────────────────

def test_paragraphs_are_packed_up_to_soft_limit():
    a, b, c = "A" * 10, "B" * 10, "C" * 10
    text = f"{a}\n\n{b}\n\n{c}"
    # a + "\n\n" + b = 22 chars fits; adding c would be 34.
    chunks = make_chunker(soft=25, hard=50).chunk_document(text)
    assert texts(chunks) == [f"{a}\n\n{b}", c]


def test_paragraph_between_soft_and_hard_limit_is_kept_whole():
    paragraph = "One sentence here. Another sentence here. A third one here."
    chunks = make_chunker(soft=20, hard=100).chunk_document(paragraph)
    assert texts(chunks) == [paragraph]


def test_chunks_never_end_mid_paragraph_when_paragraphs_fit():
    paragraphs = [f"Paragraph {i} has some words in it." for i in range(10)]
    text = "\n\n".join(paragraphs)
    chunks = make_chunker(soft=80, hard=120).chunk_document(text)
    for chunk in chunks:
        for part in chunk["text"].split("\n\n"):
            assert part in paragraphs


def test_extra_blank_lines_and_crlf_are_paragraph_breaks():
    text = "First.\r\n\r\nSecond.\n \n\n\nThird."
    chunks = make_chunker(soft=5, hard=10).chunk_document(text)
    assert texts(chunks) == ["First.", "Second.", "Third."]


def test_internal_whitespace_is_preserved():
    text = "line one\n    indented line\nline three"
    assert texts(ChunkerV2().chunk_document(text)) == [text]


# ── Level 3: sentences ──────────────────────────────────────

def test_oversized_paragraph_splits_at_sentence_boundaries():
    sentences = [f"Sentence number {i} is here." for i in range(6)]
    paragraph = " ".join(sentences)
    chunks = make_chunker(soft=60, hard=80).chunk_document(paragraph)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 60
        assert chunk["text"].endswith(".")
        assert chunk["text"].startswith("Sentence")


@pytest.mark.parametrize("terminator", ["!", "?"])
def test_exclamation_and_question_marks_are_boundaries(terminator):
    paragraph = f"aaaa bbbb{terminator} cccc dddd{terminator} eeee ffff"
    chunks = make_chunker(soft=12, hard=20).chunk_document(paragraph)
    assert texts(chunks) == [
        f"aaaa bbbb{terminator}",
        f"cccc dddd{terminator}",
        "eeee ffff",
    ]


def test_period_before_lowercase_is_not_a_boundary():
    # "e.g. the" must not split; ". Then" must.
    paragraph = "Use a tool e.g. the hammer. Then hit it."
    chunks = make_chunker(soft=10, hard=30).chunk_document(paragraph)
    assert texts(chunks) == ["Use a tool e.g. the hammer.", "Then hit it."]


# ── Level 4: hard-limit fallback ────────────────────────────

def test_oversized_sentence_is_cut_at_whitespace_within_hard_limit():
    words = ["word"] * 30  # one 149-char sentence, no terminators
    sentence = " ".join(words)
    chunks = make_chunker(soft=20, hard=32).chunk_document(sentence)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 32
        assert set(chunk["text"].split()) == {"word"}  # no word was cut
    assert non_whitespace("".join(texts(chunks))) == non_whitespace(sentence)


def test_oversized_text_without_whitespace_is_cut_exactly_at_hard_limit():
    blob = "x" * 25
    chunks = make_chunker(soft=5, hard=10).chunk_document(blob)
    assert texts(chunks) == ["x" * 10, "x" * 10, "x" * 5]


# ── Invariants ──────────────────────────────────────────────

MIXED_DOCUMENT = "\n\n".join([
    "# Title",
    "Short intro paragraph.",
    " ".join(f"Long paragraph sentence {i} goes on." for i in range(40)),
    "z" * 300,
    "Middle paragraph? Yes! It has mixed punctuation. Done.",
    " ".join(["unterminated"] * 60),
    "Final words.",
])


@pytest.mark.parametrize("soft, hard", [(50, 80), (100, 200), (200, 250)])
def test_no_chunk_exceeds_hard_limit(soft, hard):
    chunks = make_chunker(soft, hard).chunk_document(MIXED_DOCUMENT)
    assert all(len(chunk["text"]) <= hard for chunk in chunks)


@pytest.mark.parametrize("soft, hard", [(50, 80), (100, 200), (200, 250)])
def test_content_is_preserved_without_overlap(soft, hard):
    chunks = make_chunker(soft, hard).chunk_document(MIXED_DOCUMENT)
    joined = "".join(texts(chunks))
    assert non_whitespace(joined) == non_whitespace(MIXED_DOCUMENT)


def test_plain_prose_with_production_limits():
    text = "\n\n".join(
        " ".join(f"Paragraph {p} sentence {s} is plain prose." for s in range(8))
        for p in range(20)
    )
    chunks = ChunkerV2().chunk_document(text, source="notes.md")

    assert len(chunks) > 1
    assert all(len(c["text"]) <= CHUNKER_V2_HARD_LIMIT for c in chunks)
    assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert non_whitespace("".join(texts(chunks))) == non_whitespace(text)


# ══ Markdown structures (Task 22) ═══════════════════════════


def kinds(text):
    return [block.kind for block in _segment(text, headings=True)]


def part_texts(text):
    """Text of each structural split point (code line / list item / table row)."""
    (block,) = _segment(text)
    return [text[start:end] for start, end in block.parts]


def assert_valid(chunks, source_text, hard):
    """Shared invariants: hard limit respected, nothing lost or duplicated."""
    assert all(len(c["text"]) <= hard for c in chunks)
    assert non_whitespace("".join(texts(chunks))) == non_whitespace(source_text)


def code_block_of_length(length):
    return "```\n" + "a" * (length - 8) + "\n```"


# ── Code blocks ─────────────────────────────────────────────

CODE = '```python\ndef hello():\n    print("Hello")\n\n    return 42\n```'


def test_code_block_recognised_with_surrounding_prose_kept_separate():
    # No blank lines: prose must not be swallowed into the fence, or vice versa.
    text = f"Intro text.\n{CODE}\nOutro text."
    assert kinds(text) == [PROSE, CODE_BLOCK, PROSE]
    # hard = len(CODE) leaves no room to glue the adjacent prose on.
    chunks = make_chunker(soft=10, hard=len(CODE)).chunk_document(text)
    assert texts(chunks) == ["Intro text.", CODE, "Outro text."]


def test_code_block_that_fits_is_intact_with_whitespace_preserved():
    # Includes a blank line and indentation inside the fence.
    chunks = make_chunker(soft=10, hard=200).chunk_document(CODE)
    assert texts(chunks) == [CODE]


def test_code_block_is_not_sentence_split():
    # Same content as prose would be sentence-split, since it exceeds hard=40.
    code = "```\n# First step. Then the second! Why? Because.\nx = 1. \nY = 2\n```"
    assert len(make_chunker(soft=20, hard=40).chunk_document(code.strip("`\n"))) > 1
    chunks = make_chunker(soft=20, hard=100).chunk_document(code)
    assert texts(chunks) == [code]


def test_tilde_fences_and_longer_fences_are_supported():
    text = "~~~\nx = 1\n~~~"
    assert kinds(text) == [CODE_BLOCK]
    # A ``` line inside a ```` block is content, not a closing fence.
    nested = "````markdown\n```python\nx = 1\n```\n\n# Not a heading\n````"
    assert kinds(nested) == [CODE_BLOCK]
    assert texts(ChunkerV2().chunk_document(nested)) == [nested]


def test_markdown_inside_code_is_not_interpreted():
    code = "```\n- not a list\n| not | a table |\n|---|---|\n```"
    assert kinds(code) == [CODE_BLOCK]


def test_unclosed_fence_runs_to_end_of_document():
    text = "Intro.\n\n```\ncode line\n\nmore code"
    assert kinds(text) == [PROSE, CODE_BLOCK]


def test_inline_triple_backticks_are_not_a_fence():
    assert kinds("```inline``` code in prose") == [PROSE]


def test_multiple_code_blocks_are_independent():
    text = "```\na = 1\n```\nBetween them.\n```\nb = 2\n```"
    assert kinds(text) == [CODE_BLOCK, PROSE, CODE_BLOCK]
    chunks = make_chunker(soft=5, hard=15).chunk_document(text)
    assert texts(chunks) == ["```\na = 1\n```", "Between them.", "```\nb = 2\n```"]


def test_oversized_code_block_splits_at_line_boundaries():
    lines = [f"    value_{i:02d} = compute({i})  # step. Next" for i in range(30)]
    code = "```python\n" + "\n".join(lines) + "\n```"
    chunks = make_chunker(soft=150, hard=200).chunk_document(code)

    assert len(chunks) > 1
    assert_valid(chunks, code, hard=200)
    original_lines = set(code.split("\n"))
    for chunk in chunks:
        # Every line is a complete original line, indentation included.
        assert set(chunk["text"].split("\n")) <= original_lines
    # Fences are not stranded on their own.
    assert chunks[0]["text"].startswith("```python\n    value_00")
    assert chunks[-1]["text"].endswith("value_29 = compute(29)  # step. Next\n```")


def test_code_block_exactly_at_hard_limit_is_kept_whole():
    code = code_block_of_length(100)
    assert texts(make_chunker(soft=50, hard=100).chunk_document(code)) == [code]


def test_code_block_just_above_hard_limit_is_split_within_limit():
    code = "```\n" + "\n".join(["a" * 20] * 4) + "\n```"  # 91 chars
    chunks = make_chunker(soft=50, hard=90).chunk_document(code)
    assert len(chunks) == 2
    assert_valid(chunks, code, hard=90)


def test_code_line_longer_than_hard_limit_falls_back_to_hard_cut():
    code = "```\nshort\n" + "x" * 250 + "\nshort\n```"
    chunks = make_chunker(soft=50, hard=100).chunk_document(code)
    assert_valid(chunks, code, hard=100)


# ── Lists ───────────────────────────────────────────────────

def test_unordered_list_is_recognised():
    text = "- First item\n* Second item\n+ Third item"
    assert kinds(text) == [LIST]
    assert part_texts(text) == ["- First item", "* Second item", "+ Third item"]


def test_ordered_list_is_recognised():
    text = "1. First\n2. Second\n10) Tenth"
    assert kinds(text) == [LIST]
    assert part_texts(text) == ["1. First", "2. Second", "10) Tenth"]


def test_list_interrupting_prose_and_followed_by_prose():
    text = "Steps:\n1. One\n2. Two\n\nAfterwards, prose."
    assert kinds(text) == [PROSE, LIST, PROSE]


def test_list_item_with_multiple_sentences_is_not_sentence_split():
    text = "- First. Second sentence! Third?\n- Another. Item here."
    chunks = make_chunker(soft=20, hard=200).chunk_document(text)
    assert texts(chunks) == [text]


def test_list_with_blank_lines_between_items_stays_together():
    text = "- One\n\n- Two\n\n- Three"
    assert kinds(text) == [LIST]
    assert texts(make_chunker(soft=10, hard=100).chunk_document(text)) == [text]


def test_indented_continuation_stays_with_its_item():
    text = "- First item\n\n  Additional information.\n- Second item"
    assert part_texts(text) == [
        "- First item\n\n  Additional information.",
        "- Second item",
    ]


def test_lazy_continuation_line_stays_with_its_item():
    text = "- First item that wraps\nonto the next line\n- Second"
    assert part_texts(text) == ["- First item that wraps\nonto the next line", "- Second"]


def test_nested_list_stays_with_parent_item():
    text = "- Parent\n  - Child one\n  - Child two\n- Next parent"
    assert part_texts(text) == [
        "- Parent\n  - Child one\n  - Child two",
        "- Next parent",
    ]


def test_heading_after_list_ends_the_list():
    assert kinds("- item\n# Heading") == [LIST, HEADING]


def test_oversized_list_splits_between_items():
    items = [f"- Item {i}: some text. More text here." for i in range(10)]
    text = "\n".join(items)
    chunks = make_chunker(soft=100, hard=150).chunk_document(text)

    assert len(chunks) > 1
    assert_valid(chunks, text, hard=150)
    for chunk in chunks:
        assert all(line in items for line in chunk["text"].split("\n"))


def test_oversized_list_keeps_nested_children_with_parent():
    items = [f"- Parent {i}\n  - child a\n  - child b" for i in range(6)]
    text = "\n".join(items)
    chunks = make_chunker(soft=60, hard=80).chunk_document(text)
    assert_valid(chunks, text, hard=80)
    for chunk in chunks:
        assert chunk["text"].startswith("- Parent")
        assert chunk["text"].endswith("- child b")


def test_oversized_single_list_item_falls_back_to_sentences():
    long_item = "- " + " ".join(f"Sentence {i} of the item." for i in range(10))
    text = f"{long_item}\n- Short item."
    chunks = make_chunker(soft=60, hard=100).chunk_document(text)

    assert_valid(chunks, text, hard=100)
    assert chunks[0]["text"].startswith("- Sentence 0")
    assert all(c["text"].endswith(".") for c in chunks)
    assert chunks[-1]["text"].endswith("- Short item.")


# ── Tables ──────────────────────────────────────────────────

TABLE_TEXT = "| Name | Age |\n|------|-----|\n| John | 30 |\n| Jane | 28 |"


def test_table_is_recognised():
    assert kinds(TABLE_TEXT) == [TABLE]
    assert part_texts(TABLE_TEXT) == TABLE_TEXT.split("\n")


def test_table_without_outer_pipes_and_with_alignment():
    text = "Name | Age\n:--- | ---:\nJohn | 30"
    assert kinds(text) == [TABLE]


def test_pipes_without_separator_row_are_prose():
    assert kinds("a | b\nc | d") == [PROSE]


def test_table_that_fits_is_intact():
    text = f"Before.\n{TABLE_TEXT}\nAfter."
    assert kinds(text) == [PROSE, TABLE, PROSE]
    chunks = make_chunker(soft=10, hard=len(TABLE_TEXT)).chunk_document(text)
    assert texts(chunks) == ["Before.", TABLE_TEXT, "After."]


def test_table_cells_are_not_sentence_split():
    text = "| Q | A |\n|---|---|\n| Does it work? Yes. | Fine! Good. |"
    chunks = make_chunker(soft=20, hard=200).chunk_document(text)
    assert texts(chunks) == [text]


def test_oversized_table_splits_between_rows_with_header_kept():
    header = "| Name | Description |\n|------|-------------|"
    rows = [f"| row{i:02d} | Some value. Another! |" for i in range(12)]
    text = header + "\n" + "\n".join(rows)
    chunks = make_chunker(soft=120, hard=160).chunk_document(text)

    assert len(chunks) > 1
    assert_valid(chunks, text, hard=160)
    # Header and separator stay together, with at least the first data row.
    assert chunks[0]["text"].startswith(header + "\n" + rows[0])
    # No row is split internally.
    for chunk in chunks[1:]:
        assert all(line in rows for line in chunk["text"].split("\n"))


def test_table_row_longer_than_hard_limit_falls_back_to_hard_cut():
    text = "| a | b |\n|---|---|\n| " + "word " * 40 + "| x |\n| c | d |"
    chunks = make_chunker(soft=50, hard=80).chunk_document(text)
    assert_valid(chunks, text, hard=80)


# ── Adjacency, CRLF, mixed documents ────────────────────────

def test_adjacent_structures_without_blank_lines():
    text = f"{CODE}\n{TABLE_TEXT}\n- a\n- b"
    assert kinds(text) == [CODE_BLOCK, TABLE, LIST]


def test_crlf_structures():
    text = "Intro.\r\n\r\n```\r\nx = 1\r\n```\r\n- a\r\n- b\r\n\r\n| h |\r\n|---|\r\n| v |\r\n"
    assert kinds(text) == [PROSE, CODE_BLOCK, LIST, TABLE]
    chunks = make_chunker(soft=5, hard=19).chunk_document(text)
    assert texts(chunks) == ["Intro.", "```\r\nx = 1\r\n```", "- a\r\n- b", "| h |\r\n|---|\r\n| v |"]


# ── Blocks with no blank line between them ──────────────────

def test_lead_in_line_stays_with_following_list():
    # Same result as the foundation, which saw this as one paragraph.
    text = "Earlier paragraph.\n\nIdentified blockers:\n- one\n- two"
    chunks = make_chunker(soft=20, hard=100).chunk_document(text)
    assert texts(chunks) == ["Earlier paragraph.", "Identified blockers:\n- one\n- two"]


def test_prose_directly_after_code_stays_with_it_when_it_fits():
    text = f"Example:\n{CODE}\nThat prints Hello."
    assert kinds(text) == [PROSE, CODE_BLOCK, PROSE]
    assert texts(make_chunker(soft=10, hard=200).chunk_document(text)) == [text]


def test_lead_in_attaches_to_first_group_of_oversized_list():
    items = [f"- Item {i}: some text. More text here." for i in range(10)]
    text = "Steps:\n" + "\n".join(items)
    chunks = make_chunker(soft=100, hard=150).chunk_document(text)
    assert_valid(chunks, text, hard=150)
    assert chunks[0]["text"].startswith("Steps:\n- Item 0")


MIXED_MARKDOWN = """# Introduction

Normal prose. It has two sentences.

```python
def example():
    return 42
```

Some additional prose.

- First item
- Second item

| Name | Value |
|------|-------|
| A    | 1     |
| B    | 2     |

Final prose."""


def test_mixed_document_segmentation():
    assert kinds(MIXED_MARKDOWN) == [HEADING, PROSE, CODE_BLOCK, PROSE, LIST, TABLE, PROSE]


def test_mixed_document_fits_in_one_chunk_with_production_limits():
    assert texts(ChunkerV2().chunk_document(MIXED_MARKDOWN)) == [MIXED_MARKDOWN]


def test_mixed_document_with_small_limits_keeps_structures_intact():
    chunks = make_chunker(soft=40, hard=120).chunk_document(MIXED_MARKDOWN, source="doc.md")
    assert_valid(chunks, MIXED_MARKDOWN, hard=120)
    assert texts(chunks) == [
        # The heading is attached to its body, not stranded on its own.
        "# Introduction\n\nNormal prose. It has two sentences.",
        "```python\ndef example():\n    return 42\n```",
        "Some additional prose.",
        "- First item\n- Second item",
        "| Name | Value |\n|------|-------|\n| A    | 1     |\n| B    | 2     |",
        "Final prose.",
    ]


LARGE_MARKDOWN = "\n\n".join([
    MIXED_MARKDOWN,
    "```\n" + "\n".join(f"line_{i} = {i}" for i in range(80)) + "\n```",
    "\n".join(f"{i}. Step {i}. Do the thing! Check it?" for i in range(1, 40)),
    "| k | v |\n|---|---|\n" + "\n".join(f"| key{i} | val{i} |" for i in range(60)),
    " ".join(f"Prose sentence {i} here." for i in range(80)),
])


@pytest.mark.parametrize("soft, hard", [(60, 100), (200, 300), (1200, 2000)])
def test_large_markdown_document_invariants(soft, hard):
    chunks = make_chunker(soft, hard).chunk_document(LARGE_MARKDOWN)
    assert_valid(chunks, LARGE_MARKDOWN, hard=hard)


# ══ Paragraph/list fallback (Task 23) ═══════════════════════


def stripped_lines(chunks):
    return [line.strip() for c in chunks for line in c["text"].split("\n") if line.strip()]


# ── Paragraphs next to lists ────────────────────────────────

def test_paragraph_then_list_split_at_blank_line_when_both_do_not_fit():
    text = "A paragraph before.\n\n- one\n- two"
    chunks = make_chunker(soft=20, hard=100).chunk_document(text)
    assert texts(chunks) == ["A paragraph before.", "- one\n- two"]


def test_list_then_paragraph_split_at_blank_line_when_both_do_not_fit():
    text = "- one\n- two\n\nA paragraph after."
    assert kinds(text) == [LIST, PROSE]
    chunks = make_chunker(soft=15, hard=100).chunk_document(text)
    assert texts(chunks) == ["- one\n- two", "A paragraph after."]


def test_paragraphs_and_lists_are_packed_together_when_they_fit():
    text = "Intro.\n\n- one\n- two\n\nOutro."
    assert texts(make_chunker(soft=100, hard=200).chunk_document(text)) == [text]


# ── Oversized list items ────────────────────────────────────

def test_oversized_item_splits_at_its_paragraphs_before_sentences():
    first = "- First para. " + " ".join(["More of the first."] * 3)
    second = "Second para. " + " ".join(["More of the second."] * 3)
    text = f"{first}\n\n  {second}\n- Short."
    chunks = make_chunker(soft=40, hard=100).chunk_document(text)
    # Each paragraph (< hard) stays whole instead of being sentence-split.
    assert texts(chunks) == [first, second, "- Short."]


def test_oversized_item_splits_between_nested_items_never_mid_line():
    children = [f"  - child {i} has no terminator" for i in range(8)]
    text = "- Parent\n" + "\n".join(children) + "\n- Next"
    chunks = make_chunker(soft=70, hard=100).chunk_document(text)

    assert_valid(chunks, text, hard=100)
    # No line was cut (the sentence/hard-cut fallback would have cut them).
    assert set(stripped_lines(chunks)) == {line.strip() for line in text.split("\n")}
    assert chunks[0]["text"].startswith("- Parent\n  - child 0")


def test_nested_item_keeps_its_children_and_continuation_paragraph():
    child = "  - child\n    - grandchild a\n    - grandchild b\n\n    Child's own paragraph."
    text = "- Parent line\n" + child + "\n  - second child"
    chunks = make_chunker(soft=20, hard=len(child)).chunk_document(text)
    assert texts(chunks) == ["- Parent line", child.lstrip(), "- second child"]


def test_parent_paragraph_after_nested_items_is_a_split_point():
    text = "- Parent\n  - child one\n  - child two\n\n  Back in the parent item."
    chunks = make_chunker(soft=25, hard=40).chunk_document(text)
    assert texts(chunks) == [
        "- Parent\n  - child one",
        "- child two",
        "Back in the parent item.",
    ]


def test_oversized_nested_item_is_split_at_its_own_children():
    grandchildren = "\n".join(f"    - grandchild {i}" for i in range(6))
    text = "- Parent\n  - child\n" + grandchildren
    chunks = make_chunker(soft=40, hard=60).chunk_document(text)

    assert_valid(chunks, text, hard=60)
    assert set(stripped_lines(chunks)) == {line.strip() for line in text.split("\n")}


def test_nested_item_without_boundaries_falls_back_to_sentences():
    long_child = "  - " + " ".join(f"Child sentence {i} here." for i in range(6))
    text = "- Parent\n" + long_child
    chunks = make_chunker(soft=40, hard=60).chunk_document(text)

    assert len(chunks) > 2
    assert_valid(chunks, text, hard=60)
    assert all(c["text"].endswith(".") for c in chunks[1:])


def test_blank_line_inside_fenced_code_in_item_is_not_a_split_point():
    code = "  ```\n  x = 1\n\n  y = 2\n  ```"
    text = "- Example item\n\n" + code + "\n\n  Done. " + "Filler. " * 6
    chunks = make_chunker(soft=20, hard=60).chunk_document(text)

    assert_valid(chunks, text, hard=60)
    assert code.lstrip() in texts(chunks)


def test_oversized_item_with_crlf():
    text = "- Parent\r\n  - child one\r\n  - child two\r\n\r\n  Parent again.\r\n- Next\r\n"
    chunks = make_chunker(soft=5, hard=30).chunk_document(text)
    assert texts(chunks) == ["- Parent", "- child one", "- child two", "Parent again.", "- Next"]


# ── Mixed document ──────────────────────────────────────────

FALLBACK_MARKDOWN = "\n\n".join([
    "Intro paragraph. It sets the scene.",
    "Steps:\n" + "\n".join(
        f"{i}. Step {i}\n   - detail a of step {i}\n   - detail b of step {i}\n\n"
        f"   Explanation of step {i}. It continues here."
        for i in range(1, 4)
    ),
    TABLE_TEXT,
    CODE,
    " ".join(f"Closing sentence {i}." for i in range(12)),
])


@pytest.mark.parametrize("soft, hard", [(40, 70), (80, 120), (1200, 2000)])
def test_mixed_document_with_oversized_items_keeps_structures_intact(soft, hard):
    chunks = make_chunker(soft, hard).chunk_document(FALLBACK_MARKDOWN)
    assert_valid(chunks, FALLBACK_MARKDOWN, hard=hard)
    # Code block and table each fit the hard limit, so each stays whole.
    assert any(CODE in t for t in texts(chunks))
    assert any(TABLE_TEXT in t for t in texts(chunks))
    # No list line is cut.
    list_block = FALLBACK_MARKDOWN.split("\n\n| Name")[0].split("Steps:\n")[1]
    list_lines = {line.strip() for line in list_block.split("\n") if line.strip()}
    assert list_lines <= set(stripped_lines(chunks))

# ══ Headings (Task 8) ═══════════════════════════════════════
#
# The production default is section_break_level 0: no heading forces a new
# chunk. Tests that exercise forced H1–H3 section breaks set level 3 explicitly.

def level3_chunker() -> ChunkerV2:
    """Production size limits with forced H1–H3 section breaks."""
    return make_chunker(CHUNKER_V2_SOFT_LIMIT, CHUNKER_V2_HARD_LIMIT, section_break_level=3)


def test_section_break_level_default_comes_from_config():
    assert ChunkerV2().section_break_level == CHUNKER_V2_SECTION_BREAK_LEVEL == 0


# ── Recognition ─────────────────────────────────────────────

@pytest.mark.parametrize("line", [
    "# H1", "## H2", "### H3", "#### H4", "##### H5", "###### H6",
    "#", "##\tTab separated", "   ### Three-space indent",
])
def test_atx_headings_are_recognised(line):
    assert kinds(line) == [HEADING]


@pytest.mark.parametrize("text", [
    "#hashtag",
    "####### Seven markers",
    "    # Four-space indent",
    "Setext title\n============",
    "Setext title\n------------",
])
def test_invalid_headings_are_not_recognised(text):
    assert HEADING not in kinds(text)


def test_heading_inside_code_block_is_code():
    text = "```\n# comment\n## another\n```"
    assert kinds(text) == [CODE_BLOCK]
    assert texts(make_chunker(soft=10, hard=40).chunk_document(text, source="doc.md")) == [text]


def test_crlf_headings():
    text = "# Title\r\n\r\nBody.\r\n## Next\r\nMore."
    assert kinds(text) == [HEADING, PROSE, HEADING, PROSE]
    assert [text[s:e] for s, e in (b.span for b in _segment(text, headings=True))][0] == "# Title"
    assert texts(level3_chunker().chunk_document(text, source="doc.md")) == ["# Title\r\n\r\nBody.", "## Next\r\nMore."]


def test_heading_interrupts_paragraph():
    text = "Para line.\n## Section\nBody."
    assert kinds(text) == [PROSE, HEADING, PROSE]
    assert texts(level3_chunker().chunk_document(text, source="doc.md")) == ["Para line.", "## Section\nBody."]


# ── Attachment ──────────────────────────────────────────────

def test_heading_after_list_is_not_absorbed_into_list():
    # Previously the heading line was joined onto the list as one unit.
    text = "- a\n- b\n## Heading\nBody after list."
    chunks = make_chunker(soft=20, hard=40, section_break_level=0).chunk_document(text, source="doc.md")
    assert texts(chunks) == ["- a\n- b", "## Heading\nBody after list."]


def test_heading_is_not_stranded_when_previous_section_fills_chunk():
    # H4 forces no break; previously the chunk ended on "#### Next".
    text = "First paragraph text here.\n\n#### Next\n\nBody of the next section."
    chunks = make_chunker(soft=40, hard=60).chunk_document(text, source="doc.md")
    assert texts(chunks) == ["First paragraph text here.", "#### Next\n\nBody of the next section."]


def test_consecutive_headings_chain_and_attach_to_body():
    text = "Intro text.\n\n# A\n\n## B\n\nBody text."
    expected = ["Intro text.", "# A\n\n## B\n\nBody text."]
    assert texts(level3_chunker().chunk_document(text, source="doc.md")) == expected
    # Kept together even when the chain alone exceeds the soft limit.
    assert texts(make_chunker(soft=5, hard=40, section_break_level=0).chunk_document(text, source="doc.md")) == expected


def test_chain_starting_below_break_level_breaks_at_its_start():
    text = "Intro.\n\n#### Minor\n## Major\nBody."
    assert texts(level3_chunker().chunk_document(text, source="doc.md")) == ["Intro.", "#### Minor\n## Major\nBody."]


def test_oversized_section_keeps_heading_with_first_sentences():
    body = " ".join(f"Sentence {i} here." for i in range(10))
    text = "## H\n\n" + body
    chunks = make_chunker(soft=40, hard=60).chunk_document(text, source="doc.md")
    assert_valid(chunks, text, hard=60)
    assert texts(chunks)[:2] == ["## H\n\nSentence 0 here. Sentence 1 here.", "Sentence 2 here. Sentence 3 here."]


def test_oversized_code_section_keeps_heading_with_first_code_group():
    code = "```\n" + "\n".join(f"line_{i} = {i}" for i in range(30)) + "\n```"
    text = "### Code\n\n" + code
    chunks = make_chunker(soft=60, hard=100).chunk_document(text, source="doc.md")
    assert_valid(chunks, text, hard=100)
    assert texts(chunks)[0].startswith("### Code\n\n```\nline_0 = 0")


def test_heading_is_left_alone_only_when_first_body_unit_cannot_fit_with_it():
    # Documented limitation: heading + first hard-cut piece would exceed hard.
    text = "## H\n\n" + "x" * 70
    chunks = make_chunker(soft=40, hard=60).chunk_document(text, source="doc.md")
    assert texts(chunks) == ["## H", "x" * 60, "x" * 10]


# ── Section breaks ──────────────────────────────────────────

def test_h1_to_h3_start_new_chunks():
    text = "Intro.\n\n# A\nOne.\n\n## B\nTwo.\n\n### C\nThree."
    assert texts(level3_chunker().chunk_document(text, source="doc.md")) == [
        "Intro.", "# A\nOne.", "## B\nTwo.", "### C\nThree.",
    ]


def test_h4_to_h6_do_not_force_new_chunks():
    text = "Intro.\n\n#### D\nFour.\n\n##### E\nFive.\n\n###### F\nSix."
    assert texts(ChunkerV2().chunk_document(text, source="doc.md")) == [text]


SECTIONS = "\n\n".join(f"{'#' * n} Heading {n}\nBody {n}." for n in range(1, 7))


@pytest.mark.parametrize("level", range(0, 7))
def test_section_break_level_is_configurable(level):
    chunks = texts(make_chunker(soft=1200, hard=2000, section_break_level=level).chunk_document(SECTIONS, source="doc.md"))
    # Sections H1..H(level-1) stand alone; H(level) starts the last chunk,
    # which takes every deeper section. 0 disables breaks entirely.
    assert len(chunks) == max(level, 1)
    assert all(chunk.startswith("#") for chunk in chunks)
    assert non_whitespace("".join(chunks)) == non_whitespace(SECTIONS)


# ── Documents without headings ──────────────────────────────

NO_HEADINGS = (
    "Intro paragraph. It sets the scene for the steps.\nSteps:\n- First step\n"
    "- Second step with more words\n\n```python\nx = 1\n```\nClosing remark after code.\n\n"
    "| k | v |\n|---|---|\n| a | 1 |\n\n"
    + " ".join(f"Sentence {i} ends here." for i in range(8))
)


@pytest.mark.parametrize("level", [0, 3, 6])
def test_document_without_headings_is_unchanged(level):
    # Expected output captured from the implementation before heading support.
    chunks = make_chunker(soft=60, hard=90, section_break_level=level).chunk_document(NO_HEADINGS, source="doc.md")
    assert texts(chunks) == [
        "Intro paragraph. It sets the scene for the steps.\nSteps:",
        "- First step\n- Second step with more words",
        "```python\nx = 1\n```\nClosing remark after code.",
        "| k | v |\n|---|---|\n| a | 1 |\n\nSentence 0 ends here.",
        "Sentence 1 ends here. Sentence 2 ends here.",
        "Sentence 3 ends here. Sentence 4 ends here.",
        "Sentence 5 ends here. Sentence 6 ends here.",
        "Sentence 7 ends here.",
    ]


# ── Invariants on a large document with headings ───────────

HEADED_MARKDOWN = "\n\n".join([
    "# Guide",
    "Opening paragraph. It introduces the guide.",
    "## Setup",
    "Setup overview text.",  # body, so LARGE_MARKDOWN's own heading is not chained
    LARGE_MARKDOWN,
    "### Steps",
    FALLBACK_MARKDOWN,
    "#### Detail",
    "Short detail text.",
    "## Reference\n" + TABLE_TEXT,
    "##### Deep note\nA note.\n###### Deeper\n" + CODE,
])

HEADED_LINES = [line for line in HEADED_MARKDOWN.split("\n") if re.match(r"#{1,6} ", line)]


@pytest.mark.parametrize("soft, hard, level", [(60, 100, None), (200, 300, 3), (1200, 2000, 3)])
def test_headed_document_invariants(soft, hard, level):
    chunks = texts(make_chunker(soft, hard, level).chunk_document(HEADED_MARKDOWN, source="doc.md"))
    assert_valid([{"text": c} for c in chunks], HEADED_MARKDOWN, hard=hard)
    # No chunk ends on a heading line.
    assert not any(c.rsplit("\n", 1)[-1] in HEADED_LINES for c in chunks)
    # Every H1–H3 heading (none is chained to another heading here) starts a chunk.
    starts = {c.split("\n", 1)[0] for c in chunks}
    assert all(line in starts for line in HEADED_LINES if re.match(r"#{1,3} ", line))


# ── Source format: headings are Markdown-only ──────────────

@pytest.mark.parametrize("source, markdown, is_heading", [
    ("doc.md", None, True),
    ("NOTES.MD", None, True),
    ("data/raw/notes.md", None, True),
    ("data\\raw\\notes.md", None, True),
    ("config.py", None, False),
    ("notes.txt", None, False),
    ("unknown", None, False),      # the default source: no format known
    ("", None, False),
    ("config.py", True, True),     # an explicit format wins over the source
    ("doc.md", False, False),
])
def test_headings_are_recognised_only_in_markdown(source, markdown, is_heading):
    text = "Intro.\n\n# Section\nBody."
    # A recognised heading is observed through the H1 section break.
    chunker = level3_chunker() if is_heading else ChunkerV2()
    chunks = texts(chunker.chunk_document(text, source=source, markdown=markdown))
    assert chunks == (["Intro.", "# Section\nBody."] if is_heading else [text])


# Modelled on the top-level section comments in data/raw/prompts.py (also
# config.py and reranker.py), which were read as H1 headings when heading
# detection applied to every file.
_RULE = "─"
PY_CONSTANTS = f"# {_RULE * 2} Constants {_RULE * 30}"
PY_FORMATTING = f"# {_RULE * 2} Context Formatting {_RULE * 21}"
PY_BUILDER = f"# {_RULE * 2} Prompt Builder {_RULE * 25}"
PY_DOCSTRING = '"""\nprompts.py — Prompt construction for PKA-AI.\n"""'
PY_HEADERS = 'CONTEXT_HEADER = "Context:"\nQUESTION_HEADER = "Question:"'
PY_FORMAT_FN = 'def format_context(chunks):\n    return "\\n\\n".join(chunks)'
PY_BUILD_FN = 'def build_prompt(question, context):\n    return f"{context}\\n\\n{question}"'
PY_SOURCE = "\n\n".join([
    PY_DOCSTRING, PY_CONSTANTS, PY_HEADERS, PY_FORMATTING, PY_FORMAT_FN, PY_BUILDER, PY_BUILD_FN,
]) + "\n"


def test_python_top_level_comments_are_not_headings():
    # Regression: as Markdown, each comment would force a section break.
    assert texts(ChunkerV2().chunk_document(PY_SOURCE, source="prompts.py")) == [PY_SOURCE.strip()]
    assert len(level3_chunker().chunk_document(PY_SOURCE, source="prompts.md")) == 4


def test_python_file_keeps_previous_chunk_boundaries():
    # Expected output captured from the implementation before heading support:
    # a comment stays with the content before it, as an ordinary paragraph.
    chunks = make_chunker(soft=120, hard=200).chunk_document(PY_SOURCE, source="prompts.py")
    assert texts(chunks) == [
        PY_DOCSTRING + "\n\n" + PY_CONSTANTS,
        PY_HEADERS + "\n\n" + PY_FORMATTING,
        PY_FORMAT_FN + "\n\n" + PY_BUILDER,
        PY_BUILD_FN,
    ]


@pytest.mark.parametrize("soft, hard", [(60, 100), (200, 300), (1200, 2000)])
def test_non_markdown_output_ignores_headings_and_section_level(soft, hard):
    # A non-Markdown document is chunked as before heading support: no
    # heading block is formed and the section-break level has no effect.
    assert HEADING not in [b.kind for b in _segment(HEADED_MARKDOWN)]
    outputs = {
        tuple(texts(make_chunker(soft, hard, level).chunk_document(HEADED_MARKDOWN, source="doc.txt")))
        for level in (0, 3, 6)
    }
    (chunks,) = outputs
    assert_valid([{"text": c} for c in chunks], HEADED_MARKDOWN, hard=hard)
