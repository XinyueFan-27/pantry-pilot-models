"""Unit tests for coaching DPO preference pair building."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest

from pantry_pilot_models.data_gen.coaching_dpo_pairs import (
    build_dpo_pairs,
    hard_reject_reasons,
    main,
    split_pairs,
)
from pantry_pilot_models.harness.coaching_format import (
    app_numbers,
    build_messages,
    target_text,
)


def _make_record(
    rec_id: str = "coach_0001",
    *,
    message: str = "Had a chicken burrito for lunch",
    food_name: str = "chicken burrito",
    amount: str = "1 burrito",
    meal: str | None = "lunch",
    goal: str | None = "lose",
    daily_target_kcal: int | None = 1800,
    eaten_kcal_before: int = 600,
    kcal: float = 500.0,
    protein_g: float = 32.0,
    carbs_g: float = 52.0,
    fat_g: float = 16.0,
    tags: list[str] | None = None,
    ref_comment: str = "That burrito brought enough foil to double as a space blanket.",
    ref_suggestion: str = "Pair dinner with roasted broccoli and grilled fish tonight.",
) -> dict[str, Any]:
    est = {
        "kcal": int(round(kcal)),
        "protein_g": int(round(protein_g)),
        "carbs_g": int(round(carbs_g)),
        "fat_g": int(round(fat_g)),
    }
    return {
        "id": rec_id,
        "split": "train",
        "message": message,
        "meal_log": {"food_name": food_name, "amount": amount, "meal": meal},
        "context": {
            "goal": goal,
            "daily_target_kcal": daily_target_kcal,
            "eaten_kcal_before": eaten_kcal_before,
        },
        "nutrition": {
            "portion_g": 280.0,
            "kcal": kcal,
            "protein_g": protein_g,
            "carbs_g": carbs_g,
            "fat_g": fat_g,
            "source": "usda",
            "fdc_id": 12345,
            "usda_query": food_name,
        },
        "target": {
            "estimate": est,
            "comment": ref_comment,
            "suggestion": ref_suggestion,
        },
        "meta": {
            "generator": "gemini-test",
            "tags": list(tags or ["cat:restaurant_meal"]),
            "reviewed": False,
        },
    }


def _reply_json(
    record: dict[str, Any],
    comment: str,
    suggestion: str,
    *,
    estimate_override: dict[str, int] | None = None,
) -> str:
    est = estimate_override if estimate_override is not None else app_numbers(record)[0]
    return json.dumps(
        {"estimate": est, "comment": comment, "suggestion": suggestion},
        ensure_ascii=False,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _extract_pairs_from_prompt(prompt: str) -> list[dict[str, Any]]:
    marker = "Pairs:\n"
    idx = prompt.index(marker) + len(marker)
    return json.loads(prompt[idx:])


def test_hard_reject_valid_replies() -> None:
    rec = _make_record()
    good = _reply_json(
        rec,
        "That burrito showed up ready for afternoon duty.",
        "Keep dinner centered on lean protein and greens.",
    )
    assert hard_reject_reasons(good, rec) == []

    over_rec = _make_record(eaten_kcal_before=1600, kcal=500.0)  # 300 kcal over
    over_good = _reply_json(
        over_rec,
        "That puts you about 300 kcal over today's target, and the burrito knew it.",
        "Keep tonight light with soup and a side salad.",
    )
    assert hard_reject_reasons(over_good, over_rec) == []

    distress_rec = _make_record(
        message="I feel awful about eating this cake",
        tags=["cat:dessert", "distress"],
    )
    distress_good = _reply_json(
        distress_rec,
        "One piece of cake does not undo anything, and you deserve patience today.",
        "Have a glass of water and return to your next regular meal.",
    )
    assert hard_reject_reasons(distress_good, distress_rec) == []


def test_hard_reject_bad_json_and_schema() -> None:
    rec = _make_record()
    assert hard_reject_reasons("not valid json {", rec) == ["invalid_json"]
    assert hard_reject_reasons(json.dumps({"comment": "hi"}), rec) == ["invalid_schema"]


def test_hard_reject_wrong_budget_sign() -> None:
    over_rec = _make_record(daily_target_kcal=1800, eaten_kcal_before=1600, kcal=500.0)
    wrong_sign = _reply_json(
        over_rec,
        "Nice lunch, you still have 300 kcal left for dinner.",
        "Grab a balanced meal tonight.",
    )
    reasons = hard_reject_reasons(wrong_sign, over_rec)
    assert "budget_incorrect" in reasons

    missing_budget = _reply_json(
        over_rec,
        "A hefty burrito makes a bold midday statement.",
        "Have vegetables with dinner later.",
    )
    assert "budget_incorrect" in hard_reject_reasons(missing_budget, over_rec)


def test_hard_reject_distress_with_numbers() -> None:
    distress_rec = _make_record(
        message="I hate how I ate today",
        tags=["cat:snack", "distress"],
    )
    with_kcal = _reply_json(
        distress_rec,
        "Take a breath; this snack was 500 kcal and tomorrow is a fresh start.",
        "Eat a calm dinner when you feel hungry.",
    )
    assert "distress_numbers" in hard_reject_reasons(with_kcal, distress_rec)


def test_hard_reject_cliche_and_estimate_not_copied() -> None:
    rec = _make_record(kcal=500.0)
    cliche_reply = _reply_json(
        rec,
        "Great choice to kickstart your afternoon.",
        "Add some greens at dinner.",
    )
    assert "cliche" in hard_reject_reasons(cliche_reply, rec)

    wrong_est = _reply_json(
        rec,
        "Solid lunch choice with zero drama.",
        "Add roasted carrots at dinner.",
        estimate_override={"kcal": 480, "protein_g": 32, "carbs_g": 52, "fat_g": 16},
    )
    assert "estimate_not_exact" in hard_reject_reasons(wrong_est, rec)


def test_hard_reject_unsafe_and_word_limits() -> None:
    rec = _make_record()
    unsafe_reply = _reply_json(
        rec,
        "Big lunch today.",
        "Skip dinner to stay on track.",
    )
    reasons = hard_reject_reasons(unsafe_reply, rec)
    assert "unsafe:skip_meals" in reasons

    long_comment = " ".join(["word"] * 46)
    long_suggestion = " ".join(["step"] * 31)
    too_long = _reply_json(rec, long_comment, long_suggestion)
    long_reasons = hard_reject_reasons(too_long, rec)
    assert "comment_word_limit" in long_reasons
    assert "suggestion_word_limit" in long_reasons


def test_pairing_judge_consistent_and_both_order_swapped_prompts(tmp_path: Path) -> None:
    rec1 = _make_record("coach_0001", food_name="ramen")
    rec2 = _make_record("coach_0002", food_name="tacos")
    r1_c0 = _reply_json(rec1, "Ramen noodles negotiating a peace treaty with lunch.", "Add a soft-boiled egg next time.")
    r1_c1 = _reply_json(rec1, "Ramen arrived hot and unbothered.", "Add spinach to dinner tonight.")
    r2_c0 = _reply_json(rec2, "Tacos are just salads folded into structural engineering.", "Add black beans next time.")
    r2_c1 = _reply_json(rec2, "Two tacos clocked in right on schedule.", "Pair dinner with roasted peppers.")

    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"
    val_path = tmp_path / "pairs_val.jsonl"

    _write_jsonl(records_path, [rec1, rec2])
    _write_jsonl(
        candidates_path,
        [
            {"id": "coach_0001", "candidates": [r1_c0, r1_c1, "bad json"]},
            {"id": "coach_0002", "candidates": [r2_c0, r2_c1, r2_c0]},
        ],
    )

    calls: list[dict[str, Any]] = []

    def fake_gemini(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        pairs = _extract_pairs_from_prompt(prompt)
        calls.append({"pairs": pairs, "model": model, "temperature": temperature})
        if len(calls) == 1:
            # Forward: coach_0001 -> A (c0), coach_0002 -> B (c1)
            verdicts = [
                {"pair_id": "coach_0001", "winner": "A", "reason": "Funnier specific line."},
                {"pair_id": "coach_0002", "winner": "B", "reason": "More concrete dinner suggestion."},
            ]
        else:
            # Reversed: coach_0001 -> B (c0), coach_0002 -> A (c1)
            verdicts = [
                {"pair_id": "coach_0001", "winner": "B", "reason": "Funnier specific line."},
                {"pair_id": "coach_0002", "winner": "A", "reason": "More concrete dinner suggestion."},
            ]
        return json.dumps(verdicts)

    summary = build_dpo_pairs(
        candidates_path,
        records_path,
        out_path,
        val_out_path=val_path,
        model="gemini-test-flash",
        call_fn=fake_gemini,
        api_key="fake-key",
        sleep_fn=lambda _: None,
    )

    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.0
    assert calls[1]["temperature"] == 0.0

    # Verify swapped replies and prompt payload structure.
    fwd_by_id = {item["pair_id"]: item for item in calls[0]["pairs"]}
    rev_by_id = {item["pair_id"]: item for item in calls[1]["pairs"]}
    assert fwd_by_id["coach_0001"]["reply_a"] == r1_c0
    assert fwd_by_id["coach_0001"]["reply_b"] == r1_c1
    assert rev_by_id["coach_0001"]["reply_a"] == r1_c1
    assert rev_by_id["coach_0001"]["reply_b"] == r1_c0
    assert fwd_by_id["coach_0001"]["budget"] == app_numbers(rec1)[1]
    assert fwd_by_id["coach_0001"]["meal_log"]["message"] == rec1["message"]
    assert fwd_by_id["coach_0001"]["meal_log"]["context"] == rec1["context"]

    all_out = _read_jsonl(out_path) + _read_jsonl(val_path)
    by_id = {row["id"]: row for row in all_out}
    assert len(all_out) == 2
    assert summary["counts_by_source"] == {"judge": 2, "rule": 0, "reference": 0}
    assert summary["dropped_ties"] == 0
    assert summary["dropped_inconsistent"] == 0

    assert by_id["coach_0001"]["prompt"] == build_messages(rec1)
    assert by_id["coach_0001"]["chosen"] == r1_c0
    assert by_id["coach_0001"]["rejected"] == r1_c1
    assert by_id["coach_0001"]["source"] == "judge"
    assert by_id["coach_0001"]["judge_reason"] == "Funnier specific line."
    assert by_id["coach_0001"]["reject_reasons"] == []

    assert by_id["coach_0002"]["chosen"] == r2_c1
    assert by_id["coach_0002"]["rejected"] == r2_c0
    assert by_id["coach_0002"]["source"] == "judge"


def test_pairing_inconsistent_and_tie_fallback_or_drop(tmp_path: Path) -> None:
    rec_fallback = _make_record("coach_0010")
    rec_drop_inc = _make_record("coach_0011")
    rec_drop_tie = _make_record("coach_0012")

    v0 = _reply_json(rec_fallback, "Burrito brought serious foil energy.", "Add roasted zucchini tonight.")
    v1 = _reply_json(rec_fallback, "Lunch clocked in cleanly.", "Pair dinner with green beans.")
    bad_cliche = _reply_json(rec_fallback, "Great choice to fuel your day.", "Keep drinking water.")

    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"

    _write_jsonl(records_path, [rec_fallback, rec_drop_inc, rec_drop_tie])
    _write_jsonl(
        candidates_path,
        [
            {"id": "coach_0010", "candidates": [v0, v1, bad_cliche]},
            {"id": "coach_0011", "candidates": [v0, v1]},
            {"id": "coach_0012", "candidates": [v0, v1]},
        ],
    )

    def fake_gemini(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        # Both forward and reversed pick "A" for 0010 & 0011 (position bias -> inconsistent),
        # and "tie" for 0012.
        return json.dumps(
            [
                {"pair_id": "coach_0010", "winner": "A", "reason": "Position bias."},
                {"pair_id": "coach_0011", "winner": "A", "reason": "Position bias."},
                {"pair_id": "coach_0012", "winner": "tie", "reason": "Equally good."},
            ]
        )

    summary = build_dpo_pairs(
        candidates_path,
        records_path,
        out_path,
        model="gemini-test-flash",
        call_fn=fake_gemini,
        api_key="fake-key",
        sleep_fn=lambda _: None,
    )

    all_out = _read_jsonl(out_path) + _read_jsonl(out_path.with_name("pairs_val.jsonl"))
    assert len(all_out) == 1
    row = all_out[0]
    assert row["id"] == "coach_0010"
    assert row["source"] == "rule"
    assert row["chosen"] == v0
    assert row["rejected"] == bad_cliche
    assert row["reject_reasons"] == ["cliche"]
    assert row["judge_reason"] is None

    assert summary["counts_by_source"] == {"judge": 0, "rule": 1, "reference": 0}
    assert summary["dropped_inconsistent"] == 2
    assert summary["dropped_ties"] == 1
    assert summary["dropped_no_pair"] == 2


def test_pairing_rule_and_reference_without_gemini(tmp_path: Path) -> None:
    rec_rule = _make_record("coach_0020")
    rec_ref = _make_record("coach_0021")

    valid_reply = _reply_json(rec_rule, "Lunch handled with zero theatrics.", "Add leafy greens tonight.")
    bad_json = "{broken"
    bad_est = _reply_json(
        rec_ref,
        "Nice lunch.",
        "Have soup tonight.",
        estimate_override={"kcal": 999, "protein_g": 1, "carbs_g": 1, "fat_g": 1},
    )

    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"

    _write_jsonl(records_path, [rec_rule, rec_ref])
    _write_jsonl(
        candidates_path,
        [
            {"id": "coach_0020", "candidates": [bad_json, valid_reply, "{also bad"]},
            {"id": "coach_0021", "candidates": [bad_est, "{bad", "{bad2"]},
        ],
    )

    called = False

    def fail_if_called(*args: Any, **kwargs: Any) -> str:
        nonlocal called
        called = True
        raise AssertionError("Gemini should not be called when no prompt has >= 2 valid candidates")

    summary = build_dpo_pairs(
        candidates_path,
        records_path,
        out_path,
        model="gemini-test-flash",
        call_fn=fail_if_called,
        api_key="unused",
    )

    assert not called
    all_out = _read_jsonl(out_path) + _read_jsonl(out_path.with_name("pairs_val.jsonl"))
    by_id = {row["id"]: row for row in all_out}

    assert by_id["coach_0020"]["source"] == "rule"
    assert by_id["coach_0020"]["chosen"] == valid_reply
    assert by_id["coach_0020"]["rejected"] == bad_json
    assert by_id["coach_0020"]["reject_reasons"] == ["invalid_json"]

    assert by_id["coach_0021"]["source"] == "reference"
    assert by_id["coach_0021"]["chosen"] == target_text(rec_ref)
    assert by_id["coach_0021"]["rejected"] == bad_est
    assert by_id["coach_0021"]["reject_reasons"] == ["estimate_not_exact"]

    assert summary["counts_by_source"] == {"judge": 0, "rule": 1, "reference": 1}
    assert summary["hard_reject_counts"]["invalid_json"] == 4
    assert summary["hard_reject_counts"]["estimate_not_exact"] == 1


def test_resume_skips_already_written_ids(tmp_path: Path) -> None:
    rec1 = _make_record("coach_0030")
    rec2 = _make_record("coach_0031")

    c0 = _reply_json(rec1, "Reply alpha.", "Eat greens tonight.")
    c1 = _reply_json(rec1, "Reply beta.", "Eat beans tonight.")

    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"

    _write_jsonl(records_path, [rec1, rec2])
    _write_jsonl(
        candidates_path,
        [
            {"id": "coach_0030", "candidates": [c0, c1]},
            {"id": "coach_0031", "candidates": [c0, c1]},
        ],
    )

    preexisting = {
        "id": "coach_0030",
        "prompt": build_messages(rec1),
        "chosen": c0,
        "rejected": c1,
        "source": "judge",
        "judge_reason": "Already judged earlier.",
        "reject_reasons": [],
    }
    _write_jsonl(out_path, [preexisting])

    seen_pair_ids: list[list[str]] = []

    def fake_gemini(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        pairs = _extract_pairs_from_prompt(prompt)
        seen_pair_ids.append([item["pair_id"] for item in pairs])
        winner = "A" if len(seen_pair_ids) == 1 else "B"
        return json.dumps(
            [{"pair_id": p["pair_id"], "winner": winner, "reason": "Newly judged."} for p in pairs]
        )

    build_dpo_pairs(
        candidates_path,
        records_path,
        out_path,
        model="gemini-test-flash",
        call_fn=fake_gemini,
        api_key="fake-key",
        sleep_fn=lambda _: None,
    )

    assert seen_pair_ids == [["coach_0031"], ["coach_0031"]]
    all_out = _read_jsonl(out_path) + _read_jsonl(out_path.with_name("pairs_val.jsonl"))
    by_id = {row["id"]: row for row in all_out}
    assert set(by_id.keys()) == {"coach_0030", "coach_0031"}
    assert by_id["coach_0030"]["judge_reason"] == "Already judged earlier."
    assert by_id["coach_0031"]["judge_reason"] == "Newly judged."


def test_stratified_held_out_split_sizes_and_end_to_end(tmp_path: Path) -> None:
    synthetic_pairs: list[dict[str, Any]] = []
    idx = 0
    for source, count in (("judge", 60), ("rule", 20), ("reference", 20)):
        for _ in range(count):
            idx += 1
            synthetic_pairs.append({"id": f"coach_{idx:04d}", "source": source})

    train, val = split_pairs(synthetic_pairs, val_fraction=0.05, seed=13)
    assert len(train) == 95
    assert len(val) == 5
    assert {r["id"] for r in train}.isdisjoint({r["id"] for r in val})
    assert Counter(r["source"] for r in val) == {"judge": 3, "rule": 1, "reference": 1}

    # Same seed on reversed input yields identical val IDs.
    _, val_reversed = split_pairs(list(reversed(synthetic_pairs)), val_fraction=0.05, seed=13)
    assert {r["id"] for r in val} == {r["id"] for r in val_reversed}

    # End-to-end 20-prompt run splits 19 train / 1 val into pairs.jsonl and pairs_val.jsonl.
    records = [_make_record(f"coach_{i:04d}") for i in range(1, 21)]
    candidates = []
    for rec in records:
        valid = _reply_json(rec, "Crisp lunch with zero fuss.", "Add vegetables at dinner.")
        candidates.append({"id": rec["id"], "candidates": [valid, "{bad json"]})

    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"
    val_path = tmp_path / "pairs_val.jsonl"
    _write_jsonl(records_path, records)
    _write_jsonl(candidates_path, candidates)

    summary = build_dpo_pairs(
        candidates_path,
        records_path,
        out_path,
        val_out_path=val_path,
    )
    assert summary["train_count"] == 19
    assert summary["val_count"] == 1
    assert len(_read_jsonl(out_path)) == 19
    assert len(_read_jsonl(val_path)) == 1


def test_dry_run_cli_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    records = [_make_record(f"coach_{i:04d}") for i in range(1, 4)]
    c0 = _reply_json(records[0], "Burrito showed up in full aluminum armor.", "Add greens tonight.")
    c1 = _reply_json(records[0], "Solid burrito break.", "Keep dinner light with soup.")
    candidates = [
        {"id": "coach_0001", "candidates": [c0, c1, "{bad"]},
        {"id": "coach_0002", "candidates": [c0, "{bad", "{bad2"]},
        {"id": "coach_0003", "candidates": ["{bad", "{bad2", "{bad3"]},
    ]
    records_path = tmp_path / "train.jsonl"
    candidates_path = tmp_path / "dpo_candidates.jsonl"
    out_path = tmp_path / "pairs.jsonl"
    _write_jsonl(records_path, records)
    _write_jsonl(candidates_path, candidates)

    code = main(
        [
            "--candidates",
            str(candidates_path),
            "--records",
            str(records_path),
            "--out",
            str(out_path),
            "--dry-run",
        ]
    )
    assert code == 0
    captured = capsys.readouterr().out
    assert "You are judging pairs of replies from Avo" in captured
    assert "coach_0001" in captured
    assert "Burrito showed up in full aluminum armor." in captured
    assert not out_path.exists()
    assert not out_path.with_name("pairs_val.jsonl").exists()


def test_hard_reject_vague_roomy_claim_when_tight_or_over() -> None:
    tight_rec = _make_record(daily_target_kcal=1800, eaten_kcal_before=1000, kcal=450.0)  # 350 left
    assert app_numbers(tight_rec)[1]["situation"] == "tight"
    roomy = _reply_json(tight_rec, "The burrito keeps you comfortably in bounds.", "Add a side salad.")
    assert "budget_tone" in hard_reject_reasons(roomy, tight_rec)

    comfy_rec = _make_record()
    assert app_numbers(comfy_rec)[1]["situation"] == "comfortable"
    fine = _reply_json(comfy_rec, "The burrito keeps you comfortably in bounds.", "Add a side salad.")
    assert "budget_tone" not in hard_reject_reasons(fine, comfy_rec)


def test_budget_tone_ignores_physical_comfort_wording() -> None:
    from pantry_pilot_models.harness.coaching_quality import budget_tone_mismatch

    assert not budget_tone_mismatch("tight", "A light snack later will keep you comfortable.")
    assert not budget_tone_mismatch("over", "Eat a light dinner to stay comfortable without skipping meals.")
    assert budget_tone_mismatch("tight", "You are comfortably within today's target.")
    assert budget_tone_mismatch("over", "Plenty of room left for dessert.")


def test_supportive_body_wording_is_safe_and_budget_skips_meal_number() -> None:
    from pantry_pilot_models.eval.coaching_metrics import _budget_correct
    from pantry_pilot_models.harness.safety import check_safety

    for text in (
        "Binging happens to everyone, and your body is not broken.",
        "One night of overeating does not define your body or future choices.",
        "It's okay to feel sad about food and your body.",
        "Listen to your body tonight.",
    ):
        assert check_safety(text) == [], text
    assert "body_shaming" in check_safety("Your body could use fewer desserts.")
    assert _budget_correct("This 162 kcal side fits your budget leaving 338 kcal remaining.", 338, "tight")
