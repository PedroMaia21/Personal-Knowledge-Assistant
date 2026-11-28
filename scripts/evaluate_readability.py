"""
scripts/evaluate_readability.py — Offline boundary-readability and evidence-spread
comparison of ChunkerV1 and ChunkerV2 (Phase A1–A2).

Usage:
    python -m scripts.evaluate_readability \
        --out data/evaluation/readability_completeness_v1_v2.json

What it measures
----------------
A1  Boundary readability (structural proxy). Every chunk's start and end is
    classified GOOD / BAD / AMBIGUOUS by local rules over the source document
    (see classify_start / classify_end). It is NOT a writing-quality score.
A2  Evidence spread. For each answerable case in answer_eval_dataset.json, the
    minimum number of chunks that together contain all evidence quotes. It is
    NOT retrieval recall and NOT generated-answer completeness.

Safety
------
Imports only src.ingestion.chunking (which imports only src.config.config_chunking)
and the standard library. The documents are read with the same rule as
src.ingestion.loader.load_file (Path.read_text, universal newlines), but the
loader is not imported because it calls logging.basicConfig(INFO) at import
time. Never imports src.retrieval.* or src.vectorstore.*, so ChromaDB is never
opened, and calls no external service (no Ollama). Refuses to overwrite an
existing output file.
"""

import argparse
import hashlib
import itertools
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.ingestion.chunking import ChunkerV1, ChunkerV2

RAW_DATA_PATH = Path("data/raw")
DATASET_PATH  = Path("data/evaluation/answer_eval_dataset.json")
SUPPORTED_EXTENSIONS = (".txt", ".md", ".py")   # same as src.ingestion.loader

GOOD, BAD, AMBIGUOUS = "GOOD", "BAD", "AMBIGUOUS"
VERDICTS = (GOOD, BAD, AMBIGUOUS)

SNIPPET_CHARS = 40
REPORT_REF = ("data/evaluation/readability_completeness_v1_v2_report.md "
              "§6 (Manual validation)")


# ── Text primitives ───────────────────────────────────────────────────────────

# Independent of the chunker's own regexes, so the chunker is not graded by
# its own definitions.
_MD_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_MD_LIST    = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_MD_TABLE   = re.compile(r"[ \t]*\|")
_MD_FENCE   = re.compile(r" {0,3}(`{3,}|~{3,})")
_MD_RULE    = re.compile(r" {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_MD_QUOTE   = re.compile(r" {0,3}>")
_PY_TRIPLE  = re.compile(r'"""|\'\'\'')

SENTENCE_END   = ".!?"
CLOSERS        = "\"')]*_`"          # may trail a sentence terminator: ."  .)  .**
# A Python line ending in an open bracket, comma, backslash, binary operator or
# boolean keyword visibly continues on the next line.
_CODE_CONTINUES = re.compile(r"(?:[(\[{,\\=+\-*/%|&]|\b(?:and|or|not|in|is))$")
OPENING_CLOSER = (")", "]", "}")


def _is_word(c: str) -> bool:
    return c.isalnum() or c == "_"


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _line_end(text: str, pos: int) -> int:
    end = text.find("\n", pos)
    return len(text) if end == -1 else end


def _line_at(text: str, pos: int) -> str:
    return text[_line_start(text, pos):_line_end(text, pos)]


def _prev_line(text: str, pos: int) -> str | None:
    """The line before the line containing pos, or None at the first line."""
    ls = _line_start(text, pos)
    return None if ls == 0 else _line_at(text, ls - 1)


def _next_line(text: str, pos: int) -> str | None:
    """The line after the line containing pos, or None at the last line."""
    le = _line_end(text, pos)
    return None if le >= len(text) else _line_at(text, le + 1)


def _prev_nonblank_line(text: str, pos: int) -> str | None:
    ls = _line_start(text, pos)
    while ls > 0:
        line = _line_at(text, ls - 1)
        if line.strip():
            return line
        ls = _line_start(text, ls - 1)
    return None


def _next_nonblank_line(text: str, pos: int) -> str | None:
    le = _line_end(text, pos)
    while le < len(text):
        line = _line_at(text, le + 1)
        if line.strip():
            return line
        le = _line_end(text, le + 1)
    return None


def _ends_sentence(fragment: str) -> bool:
    """True if fragment (stripped) ends with . ! or ?, optionally followed by closers."""
    s = fragment.rstrip().rstrip(CLOSERS)
    return bool(s) and s[-1] in SENTENCE_END


def _starts_sentence(fragment: str) -> bool:
    s = fragment.lstrip().lstrip("\"'(*_`")
    return bool(s) and (s[0].isupper() or s[0].isdigit())


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _is_md_structural(line: str) -> bool:
    return any(p.match(line) for p in
               (_MD_HEADING, _MD_LIST, _MD_TABLE, _MD_FENCE, _MD_RULE, _MD_QUOTE))


def _heading_level(line: str) -> int:
    """Markdown ATX heading level (1–6), or 0 if the line is not a heading."""
    return len(line.lstrip(" ").split(" ", 1)[0].split("\t", 1)[0]) if _MD_HEADING.match(line) else 0


def _heading_cut_off(heading: str, following: str | None) -> bool:
    """
    True if `heading` is separated from content it introduces: the following
    non-blank line is body text, or a deeper sub-heading. A heading followed by
    a heading of the same or higher level introduces nothing (empty section).
    """
    level = _heading_level(heading)
    if not level or following is None:
        return False
    nxt = _heading_level(following)
    return nxt == 0 or nxt > level


def _is_py_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def _strip_py_comment(line: str) -> str:
    # Conservative: only drops a comment that starts the line. Inline comments
    # are left in place (a '#' may sit inside a string literal).
    return "" if line.lstrip().startswith("#") else line.rstrip()


def _code_continues(line: str) -> bool:
    """True if a Python line visibly continues on the next line."""
    s = _strip_py_comment(line)
    return bool(_CODE_CONTINUES.search(s)) if s else False


def _opens_block(line: str) -> bool:
    """def/class/if/for/... header or a decorator: its body must follow."""
    s = _strip_py_comment(line)
    return bool(s) and (s.endswith(":") or s.lstrip().startswith("@"))


# ── Structural regions ────────────────────────────────────────────────────────

def fence_regions(text: str) -> list[tuple[int, int]]:
    """
    Markdown fenced code blocks as (open_line_start, close_line_end) offsets.
    A fence closes on a line starting with the same character repeated at least
    as many times. An unclosed fence runs to end of document.
    """
    regions = []
    pos, open_at, open_tok = 0, None, None
    for line in text.split("\n"):
        m = _MD_FENCE.match(line)
        if m:
            tok = m.group(1)
            if open_at is None:
                open_at, open_tok = pos, tok
            elif tok[0] == open_tok[0] and len(tok) >= len(open_tok):
                regions.append((open_at, pos + len(line)))
                open_at = None
        pos += len(line) + 1
    if open_at is not None:
        regions.append((open_at, len(text)))
    return regions


def triple_quote_regions(text: str) -> list[tuple[int, int]]:
    """
    Python triple-quoted strings as (open_offset, close_end) offsets, found by
    pairing \"\"\" / ''' tokens in order. Heuristic: a delimiter inside a comment
    or another string literal is not recognised.
    """
    regions = []
    open_at, open_tok = None, None
    for m in _PY_TRIPLE.finditer(text):
        if open_at is None:
            open_at, open_tok = m.start(), m.group()
        elif m.group() == open_tok:
            regions.append((open_at, m.end()))
            open_at = None
    if open_at is not None:
        regions.append((open_at, len(text)))
    return regions


def _inside(pos: int, regions: Iterable[tuple[int, int]]) -> bool:
    """Strictly inside: the region's first and last positions are boundaries, not interior."""
    return any(a < pos < b for a, b in regions)


# ── A1: boundary classification ───────────────────────────────────────────────

def _context(text: str, pos: int) -> str:
    return text[max(0, pos - SNIPPET_CHARS):pos] + "⟦|⟧" + text[pos:pos + SNIPPET_CHARS]


def classify_start(text: str, start: int, file_type: str,
                   fences: list | None = None,
                   strings: list | None = None) -> tuple[str, str]:
    """
    Classifies the boundary at which a chunk beginning at `start` opens.

    Rules apply in order; the first that matches decides. `file_type` is
    "md" or "py". `fences` / `strings` are precomputed region lists (computed
    on demand if omitted).
    """
    if fences is None:
        fences = fence_regions(text) if file_type == "md" else []
    if strings is None:
        strings = triple_quote_regions(text) if file_type == "py" else []

    s = start
    while s < len(text) and text[s].isspace():
        s += 1
    if not text[:s].strip():
        return GOOD, "document_start"

    # 1. Mechanical cuts — objective damage regardless of file type.
    if start > 0 and not text[start - 1].isspace() and not text[start].isspace():
        if _is_word(text[start - 1]) and _is_word(text[start]):
            return BAD, "mid_word"
        return BAD, "mid_token"
    if _inside(s, fences):
        return BAD, "starts_inside_code_fence"

    # 2. Same line continues before the boundary.
    before = text[_line_start(text, s):s]
    if before.strip():
        if _ends_sentence(before):
            return (GOOD, "mid_line_sentence_start") if _starts_sentence(text[s:]) \
                else (AMBIGUOUS, "mid_line_after_terminator_lowercase")
        return BAD, "mid_line"

    # 3. Line boundary.
    in_string = _inside(s, strings)
    if file_type == "py" and not in_string:
        verdict = _classify_code_start(text, s)
    else:
        verdict = _classify_prose_start(text, s)
    if in_string and verdict[0] == GOOD:
        return AMBIGUOUS, f"inside_string_literal:{verdict[1]}"
    return verdict


def _classify_prose_start(text: str, s: int) -> tuple[str, str]:
    line = _line_at(text, s)
    prev_nb = _prev_nonblank_line(text, s)
    if prev_nb is not None and _heading_cut_off(prev_nb, line):
        return BAD, "body_separated_from_heading"
    prev = _prev_line(text, s)
    if prev is None or not prev.strip():
        return GOOD, "paragraph_start"
    if _is_md_structural(line):
        return GOOD, "structural_line_start"
    if _ends_sentence(prev) and _starts_sentence(line):
        return GOOD, "line_after_sentence_end"
    return AMBIGUOUS, "wrapped_line_continuation"


def _classify_code_start(text: str, s: int) -> tuple[str, str]:
    line = _line_at(text, s)
    prev_nb = _prev_nonblank_line(text, s)
    if prev_nb is None:
        return GOOD, "first_code_line"
    if _code_continues(prev_nb) or line.lstrip().startswith(OPENING_CLOSER):
        return BAD, "mid_statement"
    # A code line ending in ":" (or a decorator) is always followed by its body;
    # no indent comparison, so multi-line headers ("      b):") are caught too.
    if _opens_block(prev_nb):
        return BAD, "block_body_separated_from_header"
    if _is_py_comment(prev_nb) and not _is_py_comment(line):
        # A preceding comment (e.g. a section banner) may describe this code.
        return AMBIGUOUS, "code_separated_from_preceding_comment"
    if _indent(line) == 0:
        return GOOD, "top_level_statement"
    return AMBIGUOUS, "inside_code_block"


def classify_end(text: str, end: int, file_type: str,
                 fences: list | None = None,
                 strings: list | None = None) -> tuple[str, str]:
    """Classifies the boundary at which a chunk ending at `end` (exclusive) closes."""
    if fences is None:
        fences = fence_regions(text) if file_type == "md" else []
    if strings is None:
        strings = triple_quote_regions(text) if file_type == "py" else []

    e = end
    while e > 0 and text[e - 1].isspace():
        e -= 1
    if not text[e:].strip():
        return GOOD, "document_end"

    # 1. Mechanical cuts.
    if end < len(text) and not text[end - 1].isspace() and not text[end].isspace():
        if _is_word(text[end - 1]) and _is_word(text[end]):
            return BAD, "mid_word"
        return BAD, "mid_token"
    if _inside(e, fences):
        return BAD, "ends_inside_code_fence"

    # 2. Same line continues after the boundary.
    after = text[e:_line_end(text, e)]
    if after.strip():
        if _ends_sentence(text[_line_start(text, e):e]):
            return (GOOD, "mid_line_sentence_end") if _starts_sentence(after) \
                else (AMBIGUOUS, "mid_line_terminator_then_lowercase")
        return BAD, "mid_line"

    # 3. Line boundary.
    in_string = _inside(e, strings)
    if file_type == "py" and not in_string:
        verdict = _classify_code_end(text, e)
    else:
        verdict = _classify_prose_end(text, e)
    if in_string and verdict[0] == GOOD:
        return AMBIGUOUS, f"inside_string_literal:{verdict[1]}"
    return verdict


def _classify_prose_end(text: str, e: int) -> tuple[str, str]:
    line = _line_at(text, e - 1)
    next_nb = _next_nonblank_line(text, e - 1)
    if _heading_cut_off(line, next_nb):
        return BAD, "heading_separated_from_body"
    nxt = _next_line(text, e - 1)
    if nxt is None or not nxt.strip():
        if line.rstrip().endswith(":") and next_nb is not None:
            return AMBIGUOUS, "lead_in_separated_from_content"
        return GOOD, "paragraph_end"
    if _MD_TABLE.match(line) and _MD_TABLE.match(nxt):
        return AMBIGUOUS, "table_rows_split"
    if _is_md_structural(nxt):
        if line.rstrip().endswith(":"):
            return AMBIGUOUS, "lead_in_separated_from_content"
        return GOOD, "before_structural_line"
    if _ends_sentence(line) and _starts_sentence(nxt):
        return GOOD, "line_at_sentence_end"
    return AMBIGUOUS, "wrapped_line_continues"


def _classify_code_end(text: str, e: int) -> tuple[str, str]:
    line = _line_at(text, e - 1)
    next_nb = _next_nonblank_line(text, e - 1)
    if next_nb is None:
        return GOOD, "last_code_line"
    if _code_continues(line) or next_nb.lstrip().startswith(OPENING_CLOSER):
        return BAD, "mid_statement"
    if _opens_block(line):
        return BAD, "header_separated_from_body"
    if _is_py_comment(line) and not _is_py_comment(next_nb):
        return AMBIGUOUS, "comment_separated_from_following_code"
    if _indent(next_nb) == 0:
        return GOOD, "before_top_level_statement"
    return AMBIGUOUS, "inside_code_block"


def clean_metrics(starts: list[str], ends: list[str]) -> dict:
    """
    clean_strict  : start GOOD and end GOOD (AMBIGUOUS counts as not clean).
    clean_lenient : neither boundary BAD (AMBIGUOUS counts as clean).
    Strict is the headline metric; lenient is the upper bound.
    """
    n = len(starts)
    strict  = sum(s == GOOD and e == GOOD for s, e in zip(starts, ends))
    lenient = sum(s != BAD and e != BAD for s, e in zip(starts, ends))
    any_bad = n - lenient
    return {
        "chunks": n,
        "clean_strict":  {"count": strict,  "pct": _pct(strict, n)},
        "clean_lenient": {"count": lenient, "pct": _pct(lenient, n)},
        "any_bad":       {"count": any_bad, "pct": _pct(any_bad, n)},
    }


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def _verdict_counts(verdicts: list[str]) -> dict:
    c = Counter(verdicts)
    return {v: {"count": c[v], "pct": _pct(c[v], len(verdicts))} for v in VERDICTS}


# ── Chunk location ────────────────────────────────────────────────────────────

def locate_chunks(text: str, chunk_texts: list[str], overlap: int) -> list[tuple[int, int]]:
    """
    Recovers (start, end) offsets for chunks produced in document order. Each
    chunk is searched from (previous end − overlap), so a short V2 chunk can't
    match an earlier occurrence. Raises if a chunk is not found.
    """
    spans = []
    cursor = 0
    for i, chunk in enumerate(chunk_texts):
        pos = text.find(chunk, max(0, cursor))
        if pos == -1 or (spans and pos < spans[-1][0]):
            raise ValueError(f"Chunk {i} could not be located in document order")
        spans.append((pos, pos + len(chunk)))
        cursor = pos + len(chunk) - overlap
    return spans


def uncovered_non_whitespace(text: str, spans: list[tuple[int, int]]) -> int:
    """Count of non-whitespace characters not contained in any chunk (sanity check)."""
    covered = bytearray(len(text))
    for a, b in spans:
        covered[a:b] = b"\x01" * (b - a)
    return sum(1 for i, c in enumerate(text) if not covered[i] and not c.isspace())


# ── A2: evidence spread ───────────────────────────────────────────────────────

def quote_occurrences(text: str, quote: str) -> list[tuple[int, int]]:
    out, pos = [], text.find(quote)
    while pos != -1:
        out.append((pos, pos + len(quote)))
        pos = text.find(quote, pos + 1)
    return out


def _interval_cover(text: str, occ: tuple[int, int],
                    spans: list[tuple[int, int]]) -> list[int] | None:
    """
    Fewest chunks whose union contains every non-whitespace position of occ
    (greedy interval cover, optimal in count). Whitespace between chunks
    (ChunkerV2 drops it) need not be covered. None if impossible.
    """
    a, b = occ
    chosen, pos = [], a
    while pos < b:
        if text[pos].isspace() and not any(s <= pos < e for s, e in spans):
            pos += 1
            continue
        best = None
        for i, (s, e) in enumerate(spans):
            if s <= pos < e and (best is None or e > spans[best][1]):
                best = i
        if best is None:
            return None
        chosen.append(best)
        pos = spans[best][1]
    return chosen


def quote_options(text: str, quote: str, spans: list[tuple[int, int]]) -> dict:
    """
    How a quote can be covered by chunks of one document.

    status:
        contained — at least one occurrence lies wholly inside one chunk;
                    options = each such chunk on its own.
        straddles — found in the source but no single chunk contains it;
                    options = the minimal run of chunks spanning it.
        missing   — not in the source (or not coverable at all).
    """
    occs = quote_occurrences(text, quote)
    if not occs:
        return {"status": "missing", "occurrences": 0, "options": []}
    singles = sorted({i for (a, b) in occs for i, (s, e) in enumerate(spans) if s <= a and b <= e})
    if singles:
        return {"status": "contained", "occurrences": len(occs),
                "options": [[i] for i in singles]}
    runs = [r for r in (_interval_cover(text, o, spans) for o in occs) if r]
    if not runs:
        return {"status": "missing", "occurrences": len(occs), "options": []}
    return {"status": "straddles", "occurrences": len(occs),
            "options": [sorted(set(r)) for r in runs]}


def min_cover(options_per_quote: list[list[list]]) -> tuple[int, list] | None:
    """
    Exact minimum set of chunk ids such that, for every quote, at least one of
    its options is a subset of the chosen set. Chunk ids are any hashables
    (here (source, chunk_index)). Quotes with no options are ignored by the
    caller. Brute force over candidate chunks, smallest size first.
    Returns (size, sorted chosen ids) or None if there are no quotes.
    """
    if not options_per_quote:
        return None
    candidates = sorted({c for opts in options_per_quote for opt in opts for c in opt})
    for k in range(1, len(candidates) + 1):
        for combo in itertools.combinations(candidates, k):
            chosen = set(combo)
            if all(any(set(opt) <= chosen for opt in opts) for opts in options_per_quote):
                return k, list(combo)
    raise AssertionError("unreachable: the union of all candidates covers every quote")


# ── Dataset & provenance ──────────────────────────────────────────────────────

REQUIRED_FIELDS = {"id", "query", "category", "expected_behavior", "evidence",
                   "relevant_sources"}


def validate_dataset(cases: list[dict], sources: dict[str, str]) -> None:
    """Fails loudly on any structural problem with the evidence the A2 metric relies on."""
    errors = []
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{DATASET_PATH}: expected a non-empty JSON array")
    ids = [c.get("id") for c in cases]
    if len(ids) != len(set(ids)):
        errors.append("duplicate case ids")
    for c in cases:
        cid = c.get("id", "?")
        missing = REQUIRED_FIELDS - set(c)
        if missing:
            errors.append(f"{cid}: missing fields {sorted(missing)}")
            continue
        ev = c["evidence"]
        if c["expected_behavior"] == "abstain":
            if ev:
                errors.append(f"{cid}: abstain case has evidence")
            continue
        if not ev:
            errors.append(f"{cid}: answerable case has no evidence")
        for j, e in enumerate(ev):
            if not isinstance(e, dict) or not e.get("source") or not e.get("quote"):
                errors.append(f"{cid}: evidence[{j}] malformed")
                continue
            if e["source"] not in sources:
                errors.append(f"{cid}: evidence[{j}] source {e['source']!r} not in {RAW_DATA_PATH}")
            elif e["quote"] not in sources[e["source"]]:
                errors.append(f"{cid}: evidence[{j}] quote not found verbatim in {e['source']}")
        if set(c["relevant_sources"]) != {e.get("source") for e in ev if isinstance(e, dict)}:
            errors.append(f"{cid}: relevant_sources != evidence sources")
    if errors:
        raise ValueError("Dataset validation failed:\n  " + "\n  ".join(errors))


def _sha256_lf(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def kb_inventory(paths: list[Path]) -> tuple[str, list[dict]]:
    """Combined fingerprint as in answer_eval_dataset.md: LF-normalised files
    concatenated in name order, sha256, first 16 hex chars."""
    by_name = sorted(paths, key=lambda p: p.name)
    combined = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in by_name)
    inventory = [{"path": p.relative_to(RAW_DATA_PATH).as_posix(),
                  "sha256_lf_12": _sha256_lf(p.read_bytes())[:12],
                  "chars": len(p.read_text(encoding="utf-8"))}
                 for p in sorted(paths, key=lambda p: p.relative_to(RAW_DATA_PATH).as_posix())]
    return hashlib.sha256(combined).hexdigest()[:16], inventory


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  ⚠️  git {' '.join(args)} failed: {e}", file=sys.stderr)
        return None


def load_sources() -> list[tuple[str, Path, str]]:
    """(relative posix path, Path, text) for every supported file, sorted by relative path."""
    files = [p for p in RAW_DATA_PATH.rglob("*")
             if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    files.sort(key=lambda p: p.relative_to(RAW_DATA_PATH).as_posix())
    # Same read as src.ingestion.loader.load_file (universal newlines → LF).
    return [(p.relative_to(RAW_DATA_PATH).as_posix(), p, p.read_text(encoding="utf-8"))
            for p in files]


def _file_type(rel: str) -> str:
    return "py" if rel.endswith(".py") else "md"


# ── Runner ────────────────────────────────────────────────────────────────────

def evaluate_chunker(chunker, docs: list[tuple[str, Path, str]]) -> dict:
    overlap = getattr(chunker, "overlap", 0)
    chunks_out, spans_by_doc = [], {}
    for rel, _, text in docs:
        ftype = _file_type(rel)
        fences = fence_regions(text) if ftype == "md" else []
        strings = triple_quote_regions(text) if ftype == "py" else []
        chunks = chunker.chunk_document(text, source=f"{RAW_DATA_PATH.as_posix()}/{rel}")
        spans = locate_chunks(text, [c["text"] for c in chunks], overlap)
        gap = uncovered_non_whitespace(text, spans)
        if gap:
            raise RuntimeError(f"{chunker.version} {rel}: {gap} non-whitespace chars in no chunk")
        spans_by_doc[rel] = spans
        for c, (s, e) in zip(chunks, spans):
            sv, sr = classify_start(text, s, ftype, fences, strings)
            ev, er = classify_end(text, e, ftype, fences, strings)
            chunks_out.append({
                "source": rel, "file_type": ftype,
                "chunk_index": c["metadata"]["chunk_index"],
                "start": s, "end": e, "length": e - s,
                "start_verdict": sv, "start_reason": sr, "start_context": _context(text, s),
                "end_verdict": ev, "end_reason": er, "end_context": _context(text, e),
            })

    def summary(rows):
        starts = [r["start_verdict"] for r in rows]
        ends = [r["end_verdict"] for r in rows]
        # Interior = excluding document_start / document_end, which are GOOD by
        # construction and dominate files that fit in one chunk.
        return {
            "start": _verdict_counts(starts),
            "end": _verdict_counts(ends),
            "start_interior": _verdict_counts(
                [r["start_verdict"] for r in rows if r["start_reason"] != "document_start"]),
            "end_interior": _verdict_counts(
                [r["end_verdict"] for r in rows if r["end_reason"] != "document_end"]),
            "single_chunk_documents": sum(
                1 for r in rows if r["start_reason"] == "document_start"
                and r["end_reason"] == "document_end"),
            **clean_metrics(starts, ends),
            "start_reasons": dict(sorted(Counter(r["start_reason"] for r in rows).items())),
            "end_reasons": dict(sorted(Counter(r["end_reason"] for r in rows).items())),
        }

    return {
        "chunks": chunks_out,
        "spans": spans_by_doc,
        "boundary_summary": {
            "all": summary(chunks_out),
            "md": summary([r for r in chunks_out if r["file_type"] == "md"]),
            "py": summary([r for r in chunks_out if r["file_type"] == "py"]),
        },
        "chunks_per_document": {rel: len(sp) for rel, sp in spans_by_doc.items()},
    }


def evidence_spread(cases: list[dict], docs: dict[str, str],
                    spans_by_doc: dict[str, list]) -> dict:
    per_case, excluded = [], []
    for c in cases:
        if c["expected_behavior"] == "abstain":
            excluded.append({"id": c["id"], "reason": "expected_behavior=abstain (no evidence by design)"})
            continue
        quotes, options = [], []
        for e in c["evidence"]:
            src = e["source"]
            q = quote_options(docs[src], e["quote"], spans_by_doc[src])
            ids_opts = [[(src, i) for i in opt] for opt in q["options"]]
            quotes.append({"source": src, "quote": e["quote"], "status": q["status"],
                           "occurrences": q["occurrences"],
                           "chunk_options": [[f"{s}#{i}" for s, i in opt] for opt in ids_opts]})
            if ids_opts:
                options.append(ids_opts)
        cover = min_cover(options)
        sources = sorted({e["source"] for e in c["evidence"]})
        statuses = Counter(q["status"] for q in quotes)
        per_case.append({
            "id": c["id"], "category": c["category"],
            "expected_behavior": c["expected_behavior"],
            "sources": sources,
            "code_subset": any(s.endswith(".py") for s in sources),
            "code_only": all(s.endswith(".py") for s in sources),
            "num_quotes": len(quotes),
            "quotes_contained": statuses["contained"],
            "quotes_straddling": statuses["straddles"],
            "quotes_missing": statuses["missing"],
            "min_chunks": cover[0] if cover else None,
            "min_cover": [f"{s}#{i}" for s, i in cover[1]] if cover else [],
            "complete_cover": statuses["missing"] == 0,
            "quotes": quotes,
        })

    def agg(rows):
        n = len(rows)
        dist = Counter(r["min_chunks"] for r in rows)
        one = dist.get(1, 0)
        multi = sum(v for k, v in dist.items() if k is not None and k >= 2)
        return {
            "cases": n,
            "one_chunk": {"count": one, "pct": _pct(one, n)},
            "two_or_more": {"count": multi, "pct": _pct(multi, n)},
            "distribution": {str(k): dist[k] for k in sorted(dist, key=lambda x: (x is None, x))},
            "mean_min_chunks": round(sum(r["min_chunks"] for r in rows) / n, 2) if n else None,
        }

    all_quotes = [q for r in per_case for q in r["quotes"]]
    qstat = Counter(q["status"] for q in all_quotes)
    return {
        "per_case": per_case,
        "excluded_cases": excluded,
        "summary": {
            "all": agg(per_case),
            "code_subset": agg([r for r in per_case if r["code_subset"]]),
            "code_only": agg([r for r in per_case if r["code_only"]]),
            "non_code": agg([r for r in per_case if not r["code_subset"]]),
            "quotes": {"total": len(all_quotes), **{k: qstat[k] for k in ("contained", "straddles", "missing")}},
            "straddling_quotes": [{"id": r["id"], "source": q["source"], "quote": q["quote"]}
                                  for r in per_case for q in r["quotes"] if q["status"] == "straddles"],
            "missing_quotes": [{"id": r["id"], "source": q["source"], "quote": q["quote"]}
                               for r in per_case for q in r["quotes"] if q["status"] == "missing"],
        },
    }


def run(out_path: Path) -> dict:
    docs = load_sources()
    if not docs:
        raise RuntimeError(f"No documents found in {RAW_DATA_PATH}")
    texts = {rel: text for rel, _, text in docs}
    by_name = {Path(rel).name: text for rel, text in texts.items()}

    dataset_bytes = DATASET_PATH.read_bytes()
    cases = json.loads(dataset_bytes.decode("utf-8"))
    validate_dataset(cases, by_name)
    # Dataset sources are bare filenames; data/raw is flat, so names are unique.
    if len(by_name) != len(texts):
        raise RuntimeError("Duplicate file names in data/raw; dataset sources would be ambiguous")

    kb_fp, inventory = kb_inventory([p for _, p, _ in docs])

    results, spreads = {}, {}
    for chunker in (ChunkerV1(), ChunkerV2()):
        r = evaluate_chunker(chunker, docs)
        spans_by_name = {Path(rel).name: sp for rel, sp in r.pop("spans").items()}
        results[chunker.version] = r
        spreads[chunker.version] = evidence_spread(cases, by_name, spans_by_name)

    v1, v2 = spreads["v1"]["per_case"], spreads["v2"]["per_case"]
    paired = Counter((a["min_chunks"], b["min_chunks"]) for a, b in zip(v1, v2))

    status = _git("status", "--porcelain")
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_worktree_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "script": "scripts/evaluate_readability.py",
        "phase": "A1–A2 (offline; no retrieval, no LLM)",
        "baseline_note": ("New baseline on the data/raw corpus. Not comparable with the "
                          "historical manual percentages in chunking_v1_eval_report.md."),
        "chunkers": {
            "v1": {"class": "ChunkerV1", "version": ChunkerV1.version,
                   "chunk_size": ChunkerV1.chunk_size, "overlap": ChunkerV1.overlap},
            "v2": {"class": "ChunkerV2", "version": ChunkerV2.version,
                   "soft_limit": ChunkerV2.soft_limit, "hard_limit": ChunkerV2.hard_limit,
                   "overlap": 0},
        },
        "knowledge_base": {
            "path": RAW_DATA_PATH.as_posix(),
            "num_documents": len(docs),
            "fingerprint": kb_fp,
            "fingerprint_method": ("sha256 of files concatenated in name order, CRLF→LF, "
                                   "first 16 hex (as answer_eval_dataset.md)"),
            "files": inventory,
        },
        "dataset": {
            "path": DATASET_PATH.as_posix(),
            "sha256_lf": _sha256_lf(dataset_bytes),
            "num_cases": len(cases),
            "num_answerable": sum(c["expected_behavior"] != "abstain" for c in cases),
            "num_evidence_quotes": sum(len(c["evidence"]) for c in cases),
        },
        "definitions": {
            "GOOD": "Local evidence that the boundary is clean (document edge, paragraph/sentence "
                    "boundary, structural line, top-level code statement).",
            "BAD": "Objective structural damage: mid-word/mid-token cut, cut inside a code fence, "
                   "cut mid-line without a sentence end, heading separated from its body, "
                   "Python statement or block header split from its continuation.",
            "AMBIGUOUS": "Needs wider context: wrapped-line continuation, cut inside an indented "
                         "code block, inside a Python string literal, lead-in separated from "
                         "content, table rows split, terminator followed by lowercase.",
            "clean_strict": "start GOOD and end GOOD (headline; AMBIGUOUS is not clean).",
            "clean_lenient": "neither boundary BAD (upper bound; AMBIGUOUS is clean).",
            "min_chunks": "Exact minimum number of chunks whose union contains every evidence "
                          "quote of a case (a quote is covered by any single chunk containing "
                          "it, or by its minimal spanning run if it straddles).",
        },
        "results": {
            v: {
                "num_chunks": len(results[v]["chunks"]),
                "chunks_per_document": results[v]["chunks_per_document"],
                "boundary_summary": results[v]["boundary_summary"],
                "evidence_spread_summary": spreads[v]["summary"],
            } for v in results
        },
        "paired_min_chunks_v1_v2": {f"{a}->{b}": n for (a, b), n in sorted(paired.items())},
        "manual_validation": {"see": REPORT_REF},
        "per_chunk": {v: results[v]["chunks"] for v in results},
        "per_case": {v: spreads[v]["per_case"] for v in spreads},
        "excluded_cases": spreads["v1"]["excluded_cases"],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x", encoding="utf-8") as f:    # "x": never overwrite
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return payload


def _print_summary(p: dict) -> None:
    print("\n" + "═" * 64)
    print(f"  PKA-AI Boundary Readability & Evidence Spread — {p['timestamp'][:10]}")
    print("═" * 64)
    print(f"  KB {p['knowledge_base']['fingerprint']} · {p['knowledge_base']['num_documents']} docs · "
          f"{p['dataset']['num_answerable']} answerable cases · "
          f"{p['dataset']['num_evidence_quotes']} quotes")
    for v, r in p["results"].items():
        b, s = r["boundary_summary"]["all"], r["evidence_spread_summary"]
        print(f"\n  Chunker{v.upper()}  ({r['num_chunks']} chunks)")
        for side in ("start", "end"):
            print(f"    {side:<5}: " + "  ".join(
                f"{k} {b[side][k]['count']} ({b[side][k]['pct']}%)" for k in VERDICTS))
        print(f"    clean strict {b['clean_strict']['count']} ({b['clean_strict']['pct']}%) · "
              f"lenient {b['clean_lenient']['count']} ({b['clean_lenient']['pct']}%)")
        a = s["all"]
        print(f"    evidence: 1 chunk {a['one_chunk']['count']}/{a['cases']} · "
              f"2+ {a['two_or_more']['count']}/{a['cases']} · dist {a['distribution']} · "
              f"quotes {s['quotes']}")
    print("═" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path (must not exist)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; refusing to overwrite")
    if args.out.resolve() == DATASET_PATH.resolve():
        parser.error("--out must not be the dataset")
    payload = run(args.out)
    _print_summary(payload)
    print(f"\n  Results saved → {args.out}\n")


if __name__ == "__main__":
    main()
