"""
scripts/evaluate_reranker.py — Offline reranker evaluation (Phase 3, Stage 1).

Usage:
    python -m scripts.evaluate_reranker \
        --out data/evaluation/reranker_offline_eval.json

Compares four orderings of the SAME stored top-5 candidates per query:

    D       distance only (ascending cosine distance — semantic_search order)
    R       current reranker: src.utils.reranker.rerank()  (production code)
    R-size  distance score + continuity bonus   (size penalty removed)
    R-cont  distance score + size penalty       (continuity bonus removed)

R-size and R-cont are diagnostic ablations (decision D5): they reuse the
reranker's own signal functions and its sort procedure, with one signal
dropped. No constant is changed or tuned.

Inputs (read-only)
------------------
data/evaluation/eval_queries.json            20 queries, file-level ground truth
data/evaluation/eval_results_v{1,2}_isolated.json
                                             stored reranked top-5 per query
                                             (distance and final_score, 4 dp)
data/evaluation/distance_only_acc1.json      previous distance-only re-score
                                             (cross-check only)
data/raw/                                    knowledge base; chunk texts are
                                             rebuilt with ChunkerV1/ChunkerV2
                                             because the size penalty needs
                                             a word count and the stored
                                             results carry no text

Why this is valid without new retrieval
---------------------------------------
semantic_search_reranked() = rerank(semantic_search(q, top_k=5)). rerank()
only re-sorts those 5 chunks, so every arm is a permutation of the stored
candidates. Hit@5 / Recall@5 are identical across arms by construction (D1).

Safety
------
Imports only src.ingestion.chunking (-> src.config.config_chunking) and
src.utils.reranker (-> logging) plus the standard library. Never imports
src.retrieval.*, src.vectorstore.* or src.core.*, so ChromaDB is never
opened, and never calls Ollama. Refuses to overwrite any existing file.
Any validation failure aborts the run before anything is written.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.ingestion.chunking import ChunkerV1, ChunkerV2
from src.utils import reranker as rr

EVAL_DIR          = Path("data/evaluation")
RAW_DATA_PATH     = Path("data/raw")
QUERIES_PATH      = EVAL_DIR / "eval_queries.json"
INPUTS            = {"v1": EVAL_DIR / "eval_results_v1_isolated.json",
                     "v2": EVAL_DIR / "eval_results_v2_isolated.json"}
DISTANCE_ONLY_PATH = EVAL_DIR / "distance_only_acc1.json"
RERANKER_PATH     = Path("src/utils/reranker.py")
CHUNKING_PATH     = Path("src/ingestion/chunking.py")
SUPPORTED_EXTENSIONS = (".txt", ".md", ".py")      # same as src.ingestion.loader
CHUNKERS          = {"v1": ChunkerV1, "v2": ChunkerV2}

ARMS      = ("D", "R", "R-size", "R-cont")
ABLATIONS = ("R", "R-size", "R-cont")             # compared against D
ROUND_TOL = 2e-4      # stored distance and final_score are rounded to 4 dp


# ── Pure helpers ──────────────────────────────────────────────────────────────

def basename(path: str) -> str:
    """File name from a stored source path (stored paths use Windows '\\')."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def matches(source: str, expected: str) -> bool:
    """Same rule as evaluate_retrieval.correct_at_1 / hit_in_topk."""
    return expected in source


def first_rank(ranked: list[dict], expected: str) -> int | None:
    for pos, c in enumerate(ranked, start=1):
        if matches(c["metadata"]["source"], expected):
            return pos
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def input_order(retrieved: list[dict], tie_break: str = "stored_rank") -> list[dict]:
    """
    Reconstructs the order semantic_search() returned: ascending distance.

    Stored distances are rounded, so equal values may hide a different raw
    order. Ties are broken deterministically by stored (reranked) rank —
    ascending by default, descending for the tie-sensitivity check.
    """
    sign = 1 if tie_break == "stored_rank" else -1
    return sorted(retrieved, key=lambda e: (e["distance"], sign * e["rank"]))


def distance_ties(retrieved: list[dict]) -> list[list[int]]:
    """Groups of stored ranks that share an identical (rounded) distance."""
    by_d: dict[float, list[int]] = {}
    for e in retrieved:
        by_d.setdefault(e["distance"], []).append(e["rank"])
    return [sorted(v) for v in by_d.values() if len(v) > 1]


def score_fn(arm: str) -> Callable[[dict, list[dict]], float]:
    """
    Per-arm composite score built from the reranker's own signal functions.
    R reproduces compute_score()["final_score"]; the ablations drop one term.
    """
    def score(chunk: dict, others: list[dict]) -> float:
        ds = rr._distance_score(chunk.get("distance", 1.0))
        sb = rr._size_bonus(chunk.get("text", ""))
        cb = rr._continuity_bonus(chunk, others)
        return {"R": ds + sb + cb, "R-size": ds + cb, "R-cont": ds + sb}[arm]
    return score


def rank_with(chunks: list[dict], score: Callable[[dict, list[dict]], float]) -> list[dict]:
    """
    Same procedure as rerank(): score each chunk against all the others,
    then a stable sort by score descending (equal scores keep input order).
    """
    scored = [(score(c, [o for o in chunks if o is not c]), c) for c in chunks]
    scored_sorted = sorted(scored, key=lambda t: t[0], reverse=True)
    return [c for _, c in scored_sorted]


def rank_arm(arm: str, chunks: list[dict]) -> list[dict]:
    """Ranks distance-ordered input `chunks` under one arm."""
    if arm == "D":
        return sorted(chunks, key=lambda c: c["distance"])     # stable
    if arm == "R":
        return rr.rerank(chunks)                               # production code
    return rank_with(chunks, score_fn(arm))


def signals(chunk: dict, chunks: list[dict]) -> dict:
    others = [o for o in chunks if o["id"] != chunk["id"]]
    return {"distance_score": rr._distance_score(chunk["distance"]),
            "size_bonus": rr._size_bonus(chunk["text"]),
            "continuity_bonus": rr._continuity_bonus(chunk, others)}


def compare(base_ok: bool, arm_ok: bool) -> str:
    """Paired outcome of an arm vs D on one binary metric."""
    if arm_ok == base_ok:
        return "tied"
    return "helped" if arm_ok else "hurt"


def compare_rr(base: float, arm: float) -> str:
    if math.isclose(base, arm):
        return "tied"
    return "helped" if arm > base else "hurt"


def attribute(top_d: str, top_r: str, top_rsize: str, top_rcont: str) -> str | None:
    """
    Which signal changed rank 1 (R vs D), judged from the single-signal arms.
        continuity   : continuity alone (R-size) reproduces R; size alone (R-cont) keeps D
        size_penalty : the reverse
        either       : each signal alone reproduces R's rank-1 chunk
        combined     : anything else (only the two signals together, or an interaction)
    None if R keeps D's rank-1 chunk.
    """
    if top_r == top_d:
        return None
    if top_rsize == top_r and top_rcont == top_d:
        return "continuity"
    if top_rcont == top_r and top_rsize == top_d:
        return "size_penalty"
    if top_rsize == top_r and top_rcont == top_r:
        return "either"
    return "combined"


def sign_test_p(helped: int, hurt: int) -> float | None:
    """Exact two-sided sign test on discordant pairs (None if there are none)."""
    n = helped + hurt
    if n == 0:
        return None
    k = min(helped, hurt)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, p), 4)


def allowed_residuals(top_k: int) -> list[float]:
    return [s + rr.CONTINUITY_BONUS * n
            for s in (0.0, rr.SIZE_PENALTY) for n in range(top_k)]


# ── Knowledge base ────────────────────────────────────────────────────────────

def load_sources() -> list[tuple[str, str]]:
    """(file name, text) for every supported file in data/raw, sorted by relative path.
    Same read rule as src.ingestion.loader.load_file (universal newlines)."""
    files = [p for p in RAW_DATA_PATH.rglob("*")
             if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    files.sort(key=lambda p: p.relative_to(RAW_DATA_PATH).as_posix())
    return [(p.name, p.read_text(encoding="utf-8")) for p in files]


def chunk_texts(chunker, docs: list[tuple[str, str]]) -> dict[tuple[str, int], str]:
    """(file name, chunk_index) -> chunk text, rebuilt deterministically."""
    out = {}
    for name, text in docs:
        for c in chunker.chunk_document(text, source=name):
            out[(name, c["metadata"]["chunk_index"])] = c["text"]
    return out


def kb_fingerprint() -> str:
    """As answer_eval_dataset.md: LF-normalised files in name order, sha256, 16 hex."""
    files = sorted((p for p in RAW_DATA_PATH.rglob("*")
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
                   key=lambda p: p.name)
    data = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    return hashlib.sha256(data).hexdigest()[:16]


# ── Per-query evaluation ──────────────────────────────────────────────────────

def build_candidates(result: dict, texts: dict) -> list[dict]:
    """Stored retrieved entries -> chunk dicts shaped like semantic_search() output."""
    out = []
    for e in result["retrieved"]:
        key = (basename(e["source"]), e["chunk_index"])
        out.append({
            "id": f"{key[0]}#{key[1]}",
            "text": texts[key],
            "metadata": {"source": e["source"], "chunk_index": e["chunk_index"]},
            "distance": e["distance"],
            "stored_rank": e["rank"],
            "stored_final_score": e["final_score"],
        })
    return out


def evaluate_query(result: dict, texts: dict, tie_break: str = "stored_rank") -> dict:
    exp = result["expected_source"]
    ordered = input_order(result["retrieved"], tie_break)
    by_rank = {c["stored_rank"]: c for c in build_candidates(result, texts)}
    chunks = [by_rank[e["rank"]] for e in ordered]

    arms = {}
    for arm in ARMS:
        ranked = rank_arm(arm, chunks)
        fr = first_rank(ranked, exp)
        arms[arm] = {
            "order": [c["id"] for c in ranked],
            "top1": ranked[0]["id"],
            "top1_source": basename(ranked[0]["metadata"]["source"]),
            "correct_at_1": fr == 1,
            "first_relevant_rank": fr,
            "reciprocal_rank": round(reciprocal_rank(fr), 4),
        }
    return {"chunks": chunks, "arms": arms, "hit_at_5": first_rank(chunks, exp) is not None}


def query_record(result: dict, ev: dict, ev_alt: dict) -> dict:
    exp = result["expected_source"]
    arms = ev["arms"]
    chunk_by_id = {c["id"]: c for c in ev["chunks"]}
    attribution = attribute(arms["D"]["top1"], arms["R"]["top1"],
                            arms["R-size"]["top1"], arms["R-cont"]["top1"])

    def sig(cid):
        s = signals(chunk_by_id[cid], ev["chunks"])
        return {"chunk": cid, "matches_expected": matches(cid, exp),
                **{k: round(v, 4) for k, v in s.items()}}

    tie_sensitive = any(
        (ev["arms"][a]["correct_at_1"], ev["arms"][a]["first_relevant_rank"]) !=
        (ev_alt["arms"][a]["correct_at_1"], ev_alt["arms"][a]["first_relevant_rank"])
        for a in ARMS)

    return {
        "id": result["id"],
        "query": result["query"],
        "expected_source": exp,
        "expected_file_type": Path(exp).suffix.lstrip("."),
        "rankable": ev["hit_at_5"],
        "arms": arms,
        "vs_D": {a: {"acc1": compare(arms["D"]["correct_at_1"], arms[a]["correct_at_1"]),
                     "rr": compare_rr(arms["D"]["reciprocal_rank"], arms[a]["reciprocal_rank"])}
                 for a in ABLATIONS},
        "top1_changed_by_R": arms["R"]["top1"] != arms["D"]["top1"],
        "top1_change_signal": attribution,
        "top1_signals": {"D": sig(arms["D"]["top1"]), "R": sig(arms["R"]["top1"])},
        "distance_ties": distance_ties(result["retrieved"]),
        "tie_sensitive": tie_sensitive,
    }


def summarize(records: list[dict]) -> dict:
    n = len(records)
    rankable = [r for r in records if r["rankable"]]
    out = {"queries": n, "rankable_queries": len(rankable),
           "unrankable_ids": [r["id"] for r in records if not r["rankable"]],
           "arms": {}}
    for a in ARMS:
        acc = sum(r["arms"][a]["correct_at_1"] for r in records)
        mrr_sum = sum(r["arms"][a]["reciprocal_rank"] for r in records)
        entry = {
            "acc_at_1": {"count": acc, "of": n},
            "mrr_at_5": round(mrr_sum / n, 4) if n else None,
            "mrr_at_5_rankable": round(mrr_sum / len(rankable), 4) if rankable else None,
            "hit_at_5": sum(r["rankable"] for r in records),
        }
        if a != "D":
            acc_c = Counter(r["vs_D"][a]["acc1"] for r in records)
            rr_c = Counter(r["vs_D"][a]["rr"] for r in records)
            entry["acc1_vs_D"] = {
                "helped": acc_c["helped"], "hurt": acc_c["hurt"], "tied": acc_c["tied"],
                "net": acc_c["helped"] - acc_c["hurt"],
                "helped_ids": [r["id"] for r in records if r["vs_D"][a]["acc1"] == "helped"],
                "hurt_ids": [r["id"] for r in records if r["vs_D"][a]["acc1"] == "hurt"],
                "sign_test_p": sign_test_p(acc_c["helped"], acc_c["hurt"]),
            }
            entry["rr_vs_D"] = {
                "helped": rr_c["helped"], "hurt": rr_c["hurt"], "tied": rr_c["tied"],
                "net": rr_c["helped"] - rr_c["hurt"],
            }
            entry["top1_changed"] = sum(r["arms"][a]["top1"] != r["arms"]["D"]["top1"]
                                        for r in records)
        out["arms"][a] = entry
    out["top1_change_signal"] = dict(sorted(Counter(
        r["top1_change_signal"] for r in records if r["top1_change_signal"]).items()))
    out["by_expected_file_type"] = {
        ft: {a: {"acc_at_1": sum(r["arms"][a]["correct_at_1"] for r in grp),
                 "of": len(grp)} for a in ARMS}
            | {"R_vs_D_acc1": dict(Counter(r["vs_D"]["R"]["acc1"] for r in grp))}
        for ft in sorted({r["expected_file_type"] for r in records})
        for grp in [[r for r in records if r["expected_file_type"] == ft]]
    }
    out["tie_sensitive_ids"] = [r["id"] for r in records if r["tie_sensitive"]]
    return out


# ── Validation ────────────────────────────────────────────────────────────────

def validate_inputs(version: str, payload: dict, queries: list[dict], texts: dict) -> list[str]:
    errors = []
    k = payload["top_k"]
    if [(q["id"], q["query"], q["expected_source"]) for q in queries] != \
       [(r["id"], r["query"], r["expected_source"]) for r in payload["results"]]:
        errors.append(f"{version}: query set differs from {QUERIES_PATH}")
    if len(texts) != payload["num_chunks"]:
        errors.append(f"{version}: rebuilt {len(texts)} chunks, stored run had {payload['num_chunks']}")
    for r in payload["results"]:
        tag = f"{version}/{r['id']}"
        ret = r["retrieved"]
        if len(ret) != k:
            errors.append(f"{tag}: {len(ret)} candidates, expected {k}")
        if [e["rank"] for e in ret] != list(range(1, len(ret) + 1)):
            errors.append(f"{tag}: stored ranks are not 1..{len(ret)}")
        if len({(e['source'], e['chunk_index']) for e in ret}) != len(ret):
            errors.append(f"{tag}: duplicate candidates")
        for e in ret:
            if (basename(e["source"]), e["chunk_index"]) not in texts:
                errors.append(f"{tag}: candidate {e['source']}#{e['chunk_index']} not in rebuilt chunks")
    return errors


def validate_query(version: str, result: dict, ev: dict) -> list[str]:
    """Checks one evaluated query against the stored reranker output."""
    errors = []
    tag = f"{version}/{result['id']}"
    chunks = ev["chunks"]
    ids = sorted(c["id"] for c in chunks)
    bonuses = allowed_residuals(len(chunks))

    # 1. Every arm is a permutation of the same five candidates.
    for a in ARMS:
        if sorted(ev["arms"][a]["order"]) != ids:
            errors.append(f"{tag}: arm {a} does not use the stored candidates")

    # 2. D is ascending distance.
    d = [next(c for c in chunks if c["id"] == cid)["distance"] for cid in ev["arms"]["D"]["order"]]
    if d != sorted(d):
        errors.append(f"{tag}: D order is not ascending distance")

    # 3. Rebuilt text + metadata reproduce the stored score decomposition.
    for c in chunks:
        s = signals(c, chunks)
        recomputed = s["distance_score"] + s["size_bonus"] + s["continuity_bonus"]
        if abs(recomputed - c["stored_final_score"]) > ROUND_TOL:
            errors.append(f"{tag} {c['id']}: recomputed final_score {recomputed:.4f} "
                          f"!= stored {c['stored_final_score']:.4f}")
        resid = c["stored_final_score"] - 1.0 / (1.0 + c["distance"])
        if min(abs(resid - b) for b in bonuses) > ROUND_TOL:
            errors.append(f"{tag} {c['id']}: stored residual {resid:.4f} is not a valid bonus")

    # 4. R reproduces the stored reranked order; rank_with(R) == rerank().
    stored_order = [c["id"] for c in sorted(chunks, key=lambda c: c["stored_rank"])]
    if ev["arms"]["R"]["order"] != stored_order:
        errors.append(f"{tag}: recomputed R order {ev['arms']['R']['order']} != stored {stored_order}")
    if [c["id"] for c in rank_with(chunks, score_fn("R"))] != ev["arms"]["R"]["order"]:
        errors.append(f"{tag}: rank_with(R) disagrees with rerank()")

    # 5. Stored per-query metrics.
    if ev["arms"]["R"]["correct_at_1"] != result["correct_at_1"]:
        errors.append(f"{tag}: R correct_at_1 != stored")
    if ev["hit_at_5"] != result["hit_in_topk"]:
        errors.append(f"{tag}: hit@5 != stored")
    return errors


def cross_check_distance_only(version: str, records: list[dict], prev: dict) -> list[str]:
    errors = []
    p = prev[version]
    by_id = {q["id"]: q for q in p["per_query"]}
    d_count = sum(r["arms"]["D"]["correct_at_1"] for r in records)
    r_count = sum(r["arms"]["R"]["correct_at_1"] for r in records)
    if d_count != p["distance_only_correct_at_1_count"]:
        errors.append(f"{version}: D Acc@1 {d_count} != distance_only_acc1.json "
                      f"{p['distance_only_correct_at_1_count']}")
    if r_count != p["reranked_correct_at_1_count"]:
        errors.append(f"{version}: R Acc@1 {r_count} != distance_only_acc1.json "
                      f"{p['reranked_correct_at_1_count']}")
    for r in records:
        q = by_id.get(r["id"])
        if q is None:
            errors.append(f"{version}/{r['id']}: missing from distance_only_acc1.json")
            continue
        for mine, theirs in ((r["arms"]["D"]["correct_at_1"], q["distance_correct_at_1"]),
                             (r["arms"]["R"]["correct_at_1"], q["reranked_correct_at_1"]),
                             (r["arms"]["D"]["first_relevant_rank"], q["expected_rank_distance"]),
                             (r["arms"]["R"]["first_relevant_rank"], q["expected_rank_reranked"])):
            if mine != theirs:
                errors.append(f"{version}/{r['id']}: {mine!r} != distance_only_acc1.json {theirs!r}")
    return errors


# ── Provenance ────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  ⚠️  git {' '.join(args)} failed: {e}", file=sys.stderr)
        return None


# ── Runner ────────────────────────────────────────────────────────────────────

def run() -> dict:
    with open(QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)
    with open(DISTANCE_ONLY_PATH, encoding="utf-8") as f:
        prev = json.load(f)
    docs = load_sources()

    errors: list[str] = []
    per_version = {}
    for v, path in INPUTS.items():
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        texts = chunk_texts(CHUNKERS[v](), docs)
        input_errors = validate_inputs(v, payload, queries, texts)
        errors += input_errors
        if input_errors:
            continue
        records = []
        for r in payload["results"]:
            ev = evaluate_query(r, texts, "stored_rank")
            ev_alt = evaluate_query(r, texts, "reverse_stored_rank")
            errors += validate_query(v, r, ev)
            records.append(query_record(r, ev, ev_alt))
        errors += cross_check_distance_only(v, records, prev)
        if sum(r["arms"]["R"]["correct_at_1"] for r in records) != payload["correct_at_1_count"]:
            errors.append(f"{v}: R Acc@1 != stored correct_at_1_count")
        per_version[v] = {"payload": payload, "records": records}

    if errors:
        raise ValueError("Validation failed — nothing written:\n  " + "\n  ".join(errors))

    status = _git("status", "--porcelain")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_worktree_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "script": "scripts/evaluate_reranker.py",
        "phase": "Phase 3 Stage 1 (offline; stored top-5 only; no retrieval, no LLM, no ChromaDB)",
        "inputs": {p.as_posix(): _sha256(p) for p in
                   [QUERIES_PATH, *INPUTS.values(), DISTANCE_ONLY_PATH, RERANKER_PATH, CHUNKING_PATH]},
        "knowledge_base": {"path": RAW_DATA_PATH.as_posix(), "num_documents": len(docs),
                           "fingerprint": kb_fingerprint()},
        "stored_runs": {v: {k: d["payload"][k] for k in
                            ("git_commit", "timestamp", "embedding_model",
                             "embedding_model_digest", "num_chunks", "top_k")}
                        for v, d in per_version.items()},
        "reranker_constants": {"MIN_WORDS": rr.MIN_WORDS, "SIZE_PENALTY": rr.SIZE_PENALTY,
                               "CONTINUITY_BONUS": rr.CONTINUITY_BONUS,
                               "ADJACENCY_GAP": rr.ADJACENCY_GAP},
        "arms": {"D": "ascending cosine distance (semantic_search order)",
                 "R": "src.utils.reranker.rerank() (production)",
                 "R-size": "distance_score + continuity_bonus (no size penalty)",
                 "R-cont": "distance_score + size_bonus (no continuity bonus)"},
        "definitions": {
            "acc_at_1": "rank-1 chunk's source contains expected_source (evaluate_retrieval rule)",
            "mrr_at_5": "mean of 1/rank of the first chunk from expected_source; 0 if none in top 5; "
                        "averaged over all queries (mrr_at_5_rankable: over rankable queries only)",
            "rankable": "expected_source appears in the stored top 5 (identical for every arm)",
            "helped/hurt/tied": "paired per query vs D; acc1 on correct_at_1, rr on reciprocal rank",
            "top1_change_signal": "which signal changed R's rank-1 chunk vs D, from the single-signal arms",
            "tie_sensitive": "a metric changes if equal stored (4 dp) distances are ordered the other way",
        },
        "validation": {
            "passed": True,
            "checks": [
                "query sets identical to eval_queries.json",
                "rebuilt chunk count equals stored num_chunks; every candidate found",
                "every arm is a permutation of the same 5 stored candidates",
                "D is ascending distance",
                "recomputed final_score within 2e-4 of stored for every candidate",
                "stored final_score - 1/(1+d) is a valid size+continuity bonus",
                "recomputed rerank() order equals stored order for every query",
                "rank_with(R) equals rerank() for every query",
                "R correct_at_1 / hit@5 equal stored per-query values and counts",
                "D and R Acc@1 and first-relevant ranks equal distance_only_acc1.json",
            ],
        },
        "summary": {v: summarize(d["records"]) for v, d in per_version.items()},
        "per_query": {v: d["records"] for v, d in per_version.items()},
    }


def _print_summary(p: dict) -> None:
    print("\n" + "═" * 64)
    print(f"  PKA-AI Offline Reranker Evaluation — {p['timestamp'][:10]}")
    print("═" * 64)
    for v, s in p["summary"].items():
        print(f"\n  Chunker{v.upper()}  ({s['queries']} queries, {s['rankable_queries']} rankable)")
        for a in ARMS:
            e = s["arms"][a]
            line = f"    {a:<7} Acc@1 {e['acc_at_1']['count']:>2}/{e['acc_at_1']['of']}  MRR@5 {e['mrr_at_5']:.3f}"
            if a != "D":
                c = e["acc1_vs_D"]
                line += f"  vs D: +{c['helped']} −{c['hurt']} ={c['tied']} net {c['net']:+d}"
            print(line)
        print(f"    rank-1 changes by signal: {s['top1_change_signal']}")
    print("═" * 64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path (must not exist)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; refusing to overwrite")
    try:
        payload = run()
    except ValueError as e:
        print(f"❌ {e}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:    # never overwrite
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    _print_summary(payload)
    print(f"\n  Results saved → {args.out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
