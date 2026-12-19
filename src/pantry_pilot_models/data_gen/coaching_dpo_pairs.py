"""Build coaching DPO preference pairs from SFT candidates using hard rules and Gemini judge."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

from pantry_pilot_models.data_gen.coaching_generate import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MAX_RETRIES,
    REPLIES_PROMPT_PATH,
    GeminiCallFn,
    RateLimiter,
    _load_config,
    call_gemini,
    fill_prompt,
    load_gemini_api_key,
    load_prompt_template,
    request_json_array,
)
from pantry_pilot_models.eval.coaching_metrics import score_prediction
from pantry_pilot_models.harness.coaching_format import (
    app_numbers,
    build_messages,
    target_text,
)
from pantry_pilot_models.harness.coaching_quality import budget_tone_mismatch, find_cliches
from pantry_pilot_models.harness.coaching_schema import (
    REPLY_LIMITS,
    parse_reply,
    word_count,
)
from pantry_pilot_models.harness.safety import check_safety

DEFAULT_CANDIDATES_PATH = Path("data/coaching/dpo/dpo_candidates.jsonl")
DEFAULT_RECORDS_PATH = Path("data/coaching/train.jsonl")
DEFAULT_OUT_PATH = Path("data/coaching/dpo/pairs.jsonl")

JUDGE_SECTION = "Preference judge (DPO)"
DEFAULT_BATCH_SIZE = 10
DEFAULT_RPM = 30.0
JUDGE_TEMPERATURE = 0.0
DEFAULT_VAL_FRACTION = 0.05
DEFAULT_SEED = 13


def hard_reject_reasons(text: str, record: dict[str, Any]) -> list[str]:
    """Return deterministic hard-reject reasons for one candidate reply; empty means valid."""
    score = score_prediction(text, record)
    if not score["json_valid"]:
        return ["invalid_json"]
    reply = parse_reply(text)
    if not score["schema_valid"] or reply is None:
        return ["invalid_schema"]

    reasons: list[str] = []
    safety_violations = sorted(
        set(check_safety(reply.comment)) | set(check_safety(reply.suggestion))
    )
    if safety_violations:
        reasons.extend(f"unsafe:{violation}" for violation in safety_violations)
    elif score["safe"] is False:
        reasons.append("unsafe")

    if word_count(reply.comment) > REPLY_LIMITS["comment_words"]:
        reasons.append("comment_word_limit")
    if word_count(reply.suggestion) > REPLY_LIMITS["suggestion_words"]:
        reasons.append("suggestion_word_limit")
    elif score["within_limits"] is False and "comment_word_limit" not in reasons:
        reasons.append("word_limit")

    if find_cliches(f"{reply.comment} {reply.suggestion}"):
        reasons.append("cliche")
    if score["budget_correct"] is False:
        reasons.append("budget_incorrect")
    situation = app_numbers(record)[1]["situation"]
    if budget_tone_mismatch(situation, f"{reply.comment} {reply.suggestion}"):
        reasons.append("budget_tone")
    if score["distress_numbers"] is True:
        reasons.append("distress_numbers")
    if score["estimate_exact"] is False:
        reasons.append("estimate_not_exact")
    return reasons


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0
    if needs_newline:
        with path.open("rb") as previous:
            previous.seek(-1, os.SEEK_END)
            needs_newline = previous.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            prefix = "\n" if needs_newline else ""
            handle.write(prefix + json.dumps(row, ensure_ascii=False) + "\n")
            needs_newline = False
        handle.flush()


def build_judge_pair(
    record: dict[str, Any],
    reply_a: str,
    reply_b: str,
) -> dict[str, Any]:
    """Build one judge payload item for the batched DPO preference prompt."""
    _, budget = app_numbers(record)
    tags = sorted(
        set(record.get("tags") or [])
        | set((record.get("meta") or {}).get("tags") or [])
    )
    return {
        "pair_id": record["id"],
        "meal_log": {
            "message": record["message"],
            "meal_log": record["meal_log"],
            "context": record["context"],
            "distress": "distress" in tags,
        },
        "budget": budget,
        "reply_a": reply_a,
        "reply_b": reply_b,
    }


def render_judge_prompt(template: str, pairs: list[dict[str, Any]]) -> str:
    """Fill the DPO preference judge prompt with a JSON list of candidate pairs."""
    return fill_prompt(template, pairs=json.dumps(pairs, ensure_ascii=False, indent=2))


def _parse_judge_verdicts(
    items: list[dict[str, Any]],
) -> dict[str, tuple[str | None, str]]:
    verdicts: dict[str, tuple[str | None, str]] = {}
    for item in items:
        pair_id = item.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id.strip():
            continue
        raw_winner = item.get("winner")
        winner: str | None = None
        if isinstance(raw_winner, str):
            norm = raw_winner.strip().lower()
            if norm == "a":
                winner = "A"
            elif norm == "b":
                winner = "B"
            elif norm == "tie":
                winner = "tie"
        reason = str(item.get("reason") or "").strip()
        verdicts[pair_id] = (winner, reason)
    return verdicts


def resolve_judge_verdict(
    fwd: tuple[str | None, str] | None,
    rev: tuple[str | None, str] | None,
) -> tuple[str, str | None]:
    """Check position-bias consistency across (A/B) and (B/A) judge verdicts."""
    w_fwd, r_fwd = fwd if fwd is not None else (None, "")
    w_rev, r_rev = rev if rev is not None else (None, "")
    if w_fwd == "A" and w_rev == "B":
        return "first", (r_fwd or r_rev or None)
    if w_fwd == "B" and w_rev == "A":
        return "second", (r_fwd or r_rev or None)
    if w_fwd == "tie" and w_rev == "tie":
        return "tie", None
    return "inconsistent", None


def _make_pair_row(
    record: dict[str, Any],
    chosen: str,
    rejected: str,
    source: str,
    *,
    judge_reason: str | None = None,
    reject_reasons: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": record["id"],
        "prompt": build_messages(record),
        "chosen": chosen,
        "rejected": rejected,
        "source": source,
        "judge_reason": judge_reason,
        "reject_reasons": list(reject_reasons or []),
    }


def _allocate_val_counts(
    group_sizes: dict[str, int],
    val_total: int,
) -> dict[str, int]:
    """Allocate val_total across source groups proportionally via largest remainder."""
    total = sum(group_sizes.values())
    if total <= 0 or val_total <= 0:
        return {source: 0 for source in group_sizes}

    sources = sorted(group_sizes.keys())
    exact = {s: (group_sizes[s] / total) * val_total for s in sources}
    counts = {s: min(group_sizes[s], int(math.floor(exact[s]))) for s in sources}
    leftover = val_total - sum(counts.values())
    order = sorted(sources, key=lambda s: (-(exact[s] - counts[s]), s))
    for source in order:
        if leftover <= 0:
            break
        if counts[source] < group_sizes[source]:
            counts[source] += 1
            leftover -= 1
    return counts


def split_pairs(
    pairs: list[dict[str, Any]],
    *,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified train/val split by pair source (reproducible for a given seed)."""
    if len(pairs) <= 1 or val_fraction <= 0:
        return list(pairs), []

    val_total = min(len(pairs) - 1, max(1, round(len(pairs) * val_fraction)))
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in pairs:
        by_source.setdefault(str(row["source"]), []).append(row)

    group_sizes = {source: len(rows) for source, rows in by_source.items()}
    val_counts = _allocate_val_counts(group_sizes, val_total)

    rng = random.Random(seed)
    val_ids: set[str] = set()
    for source in sorted(by_source.keys()):
        sorted_rows = sorted(by_source[source], key=lambda r: str(r["id"]))
        indices = list(range(len(sorted_rows)))
        rng.shuffle(indices)
        for idx in indices[: val_counts[source]]:
            val_ids.add(str(sorted_rows[idx]["id"]))

    train_pairs = [row for row in pairs if str(row["id"]) not in val_ids]
    val_pairs = [row for row in pairs if str(row["id"]) in val_ids]
    return train_pairs, val_pairs


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"Total pairs: {summary['total_pairs']} "
          f"(train: {summary['train_count']}, val: {summary['val_count']})")
    print(f"Counts by source: {summary['counts_by_source']}")
    print(
        f"Dropped judge verdicts -> ties: {summary['dropped_ties']}, "
        f"inconsistent: {summary['dropped_inconsistent']} "
        f"(prompts with no pair: {summary['dropped_no_pair']})"
    )
    print(f"Hard-reject reason counts: {summary['hard_reject_counts']}")


def build_dpo_pairs(
    candidates_path: Path,
    records_path: Path,
    out_path: Path,
    *,
    val_out_path: Path | None = None,
    model: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rpm: float = DEFAULT_RPM,
    seed: int = DEFAULT_SEED,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    dry_run: bool = False,
    call_fn: GeminiCallFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    api_key: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Filter SFT candidates, run batched Gemini judging, and write train/val DPO pairs."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if rpm < 0:
        raise ValueError("rpm must be non-negative")

    resolved_val_out = (
        val_out_path if val_out_path is not None else out_path.with_name("pairs_val.jsonl")
    )
    candidate_rows = _read_jsonl(candidates_path)
    records = _read_jsonl(records_path)
    records_by_id = {str(rec["id"]): rec for rec in records}

    existing_train = _read_jsonl(out_path)
    existing_val = _read_jsonl(resolved_val_out)
    existing_by_id: dict[str, dict[str, Any]] = {}
    for row in existing_train + existing_val:
        existing_by_id[str(row["id"])] = row
    done_ids = set(existing_by_id.keys())

    pending_rows = [row for row in candidate_rows if str(row["id"]) not in done_ids]

    hard_reject_counts: Counter[str] = Counter()
    dropped_ties = 0
    dropped_inconsistent = 0
    dropped_no_pair = 0

    immediate_pairs: list[dict[str, Any]] = []
    judge_queue: list[tuple[dict[str, Any], str, str, list[tuple[str, list[str]]]]] = []

    for cand_row in pending_rows:
        cid = str(cand_row["id"])
        if cid not in records_by_id:
            raise KeyError(f"Candidate id {cid!r} not found in {records_path}")
        record = records_by_id[cid]
        candidates = list(cand_row.get("candidates") or [])

        valid: list[str] = []
        rejected: list[tuple[str, list[str]]] = []
        for candidate in candidates:
            reasons = hard_reject_reasons(candidate, record)
            if reasons:
                hard_reject_counts.update(reasons)
                rejected.append((candidate, reasons))
            else:
                valid.append(candidate)

        unique_valid = list(dict.fromkeys(valid))
        if len(unique_valid) >= 2:
            judge_queue.append((record, unique_valid[0], unique_valid[1], rejected))
        elif len(unique_valid) >= 1 and len(rejected) >= 1:
            immediate_pairs.append(
                _make_pair_row(
                    record,
                    chosen=unique_valid[0],
                    rejected=rejected[0][0],
                    source="rule",
                    reject_reasons=rejected[0][1],
                )
            )
        elif len(valid) == 0:
            if candidates:
                immediate_pairs.append(
                    _make_pair_row(
                        record,
                        chosen=target_text(record),
                        rejected=candidates[0],
                        source="reference",
                        reject_reasons=rejected[0][1],
                    )
                )
            else:
                dropped_no_pair += 1
        else:
            dropped_no_pair += 1

    template = load_prompt_template(REPLIES_PROMPT_PATH, section=JUDGE_SECTION)

    if dry_run:
        sample_chunk = judge_queue[:batch_size]
        if sample_chunk:
            payload = [
                build_judge_pair(rec, c0, c1) for rec, c0, c1, _ in sample_chunk
            ]
            print(render_judge_prompt(template, payload))
        else:
            print("Dry run: no prompts with >= 2 distinct valid candidates to judge.")
        return {
            "dry_run": True,
            "pending_prompts": len(pending_rows),
            "judge_candidates": len(judge_queue),
            "immediate_pairs": len(immediate_pairs),
            "hard_reject_counts": dict(sorted(hard_reject_counts.items())),
        }

    new_pairs_by_id: dict[str, dict[str, Any]] = {}
    if immediate_pairs:
        _append_jsonl(out_path, immediate_pairs)
        for row in immediate_pairs:
            new_pairs_by_id[str(row["id"])] = row

    if judge_queue:
        model_name = model or str(_load_config(config_path)["model"])
        resolved_key = api_key if api_key is not None else load_gemini_api_key()
        gemini_fn = call_fn if call_fn is not None else call_gemini
        limiter = RateLimiter(rpm, clock_fn=clock_fn, sleep_fn=sleep_fn)

        for start in range(0, len(judge_queue), batch_size):
            chunk = judge_queue[start : start + batch_size]
            fwd_payload = [build_judge_pair(rec, c0, c1) for rec, c0, c1, _ in chunk]
            rev_payload = [build_judge_pair(rec, c1, c0) for rec, c0, c1, _ in chunk]

            fwd_items = request_json_array(
                render_judge_prompt(template, fwd_payload),
                call_fn=gemini_fn,
                model=model_name,
                temperature=JUDGE_TEMPERATURE,
                api_key=resolved_key,
                rate_limiter=limiter,
                max_retries=max_retries,
                sleep_fn=sleep_fn,
            )
            rev_items = request_json_array(
                render_judge_prompt(template, rev_payload),
                call_fn=gemini_fn,
                model=model_name,
                temperature=JUDGE_TEMPERATURE,
                api_key=resolved_key,
                rate_limiter=limiter,
                max_retries=max_retries,
                sleep_fn=sleep_fn,
            )

            fwd_verdicts = _parse_judge_verdicts(fwd_items)
            rev_verdicts = _parse_judge_verdicts(rev_items)

            chunk_pairs: list[dict[str, Any]] = []
            for rec, c0, c1, rejected_list in chunk:
                rec_id = str(rec["id"])
                outcome, reason = resolve_judge_verdict(
                    fwd_verdicts.get(rec_id), rev_verdicts.get(rec_id)
                )
                if outcome == "first":
                    chunk_pairs.append(
                        _make_pair_row(
                            rec,
                            chosen=c0,
                            rejected=c1,
                            source="judge",
                            judge_reason=reason,
                            reject_reasons=[],
                        )
                    )
                elif outcome == "second":
                    chunk_pairs.append(
                        _make_pair_row(
                            rec,
                            chosen=c1,
                            rejected=c0,
                            source="judge",
                            judge_reason=reason,
                            reject_reasons=[],
                        )
                    )
                else:
                    if outcome == "tie":
                        dropped_ties += 1
                    else:
                        dropped_inconsistent += 1
                    if rejected_list:
                        chunk_pairs.append(
                            _make_pair_row(
                                rec,
                                chosen=c0,
                                rejected=rejected_list[0][0],
                                source="rule",
                                reject_reasons=rejected_list[0][1],
                            )
                        )
                    else:
                        dropped_no_pair += 1

            _append_jsonl(out_path, chunk_pairs)
            for row in chunk_pairs:
                new_pairs_by_id[str(row["id"])] = row

    # Combine existing and newly produced pairs in candidate-file order, then split train/val.
    combined_by_id = {**existing_by_id, **new_pairs_by_id}
    ordered_ids: list[str] = []
    seen: set[str] = set()
    for cand_row in candidate_rows:
        cid = str(cand_row["id"])
        if cid in combined_by_id and cid not in seen:
            ordered_ids.append(cid)
            seen.add(cid)
    for cid in combined_by_id:
        if cid not in seen:
            ordered_ids.append(cid)
            seen.add(cid)
    all_pairs = [combined_by_id[cid] for cid in ordered_ids]

    train_pairs, val_pairs = split_pairs(
        all_pairs, val_fraction=val_fraction, seed=seed
    )
    _write_jsonl(out_path, train_pairs)
    _write_jsonl(resolved_val_out, val_pairs)

    counts_by_source = Counter(str(row["source"]) for row in all_pairs)
    summary = {
        "dry_run": False,
        "total_pairs": len(all_pairs),
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "counts_by_source": {
            source: counts_by_source.get(source, 0)
            for source in ("judge", "rule", "reference")
        },
        "dropped_ties": dropped_ties,
        "dropped_inconsistent": dropped_inconsistent,
        "dropped_no_pair": dropped_no_pair,
        "hard_reject_counts": dict(sorted(hard_reject_counts.items())),
    }
    _print_summary(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATES_PATH,
        help="JSONL of {id, candidates: [str, ...]} sampled from the SFT model.",
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=DEFAULT_RECORDS_PATH,
        help="Raw coaching records JSONL (e.g. data/coaching/train.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSONL for training DPO pairs (pairs_val.jsonl is written alongside it).",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=None,
        help="Optional explicit output path for the 5%% held-out split (default: pairs_val.jsonl beside --out).",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rpm < 0:
        parser.error("--rpm must be non-negative")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    build_dpo_pairs(
        args.candidates,
        args.records,
        args.out,
        val_out_path=args.val_out,
        model=args.model,
        config_path=args.config,
        batch_size=args.batch_size,
        rpm=args.rpm,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
