import json
import subprocess
import sys
from pathlib import Path

import pytest

from pantry_pilot_models.harness.chat_format import (
    SYSTEM_PROMPT,
    build_messages,
    build_user_content,
    target_text,
)
from pantry_pilot_models.harness.rewards import parse_intent, total_reward
from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LINES = (ROOT / "data/samples/intent_samples.jsonl").read_text(
    encoding="utf-8"
).splitlines()
SAMPLES = [json.loads(line) for line in SAMPLE_LINES]


@pytest.mark.parametrize("record", SAMPLES, ids=[record["id"] for record in SAMPLES])
def test_target_text(record: dict) -> None:
    reordered = dict(reversed(list(record["target"].items())))
    result = target_text({**record, "target": reordered})
    intent = parse_intent(result)
    assert intent is not None
    assert intent.model_dump() == record["target"]
    assert total_reward(result, record["target"]) == 1.0
    assert list(json.loads(result)) == list(ChatIntent.model_fields)


def test_user_content() -> None:
    record = {**SAMPLES[0], "message": "晚餐吃什么？"}
    expected = {
        key: record["context"][key]
        for key in (
            "today", "context_date", "timezone", "plan_version",
            "current_meals", "catalog", "history",
        )
    }
    expected["message"] = record["message"]
    result = build_user_content(record)
    assert record["message"] in result
    assert json.loads(result) == expected
    assert result == json.dumps(expected, ensure_ascii=False, separators=(",", ":"))


def test_system_prompt() -> None:
    suffix = (
        "Reply with one JSON object with exactly these keys in this order: action, "
        "date, meal, recipe_id, dish_name, details, food_name, amount, wants_adjust. "
        "Use null for fields that do not apply."
    )
    source = (
        ROOT / "src/pantry_pilot_models/data_gen/prompts/batch_01.md"
    ).read_text(encoding="utf-8")
    rules = source.split("## The app's rules", 1)[1]
    original = rules.split("```text\n", 1)[1].split("\n```", 1)[0]
    assert SYSTEM_PROMPT.startswith("Interpret the latest user message")
    assert SYSTEM_PROMPT == original + "\n\n" + suffix


def test_export_sft(tmp_path: Path) -> None:
    in_dir = tmp_path / "intent"
    out_dir = tmp_path / "export" / "sft"
    in_dir.mkdir()
    splits = {"train": SAMPLE_LINES[:2], "val": SAMPLE_LINES[2:3], "test": SAMPLE_LINES[3:6]}
    for split, lines in splits.items():
        (in_dir / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable, "-m", "pantry_pilot_models.data_gen.export_sft",
            "--in-dir", str(in_dir), "--out-dir", str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for split, lines in splits.items():
        output = (out_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(output) == len(lines)
        assert f"{split}: {len(lines)}" in result.stdout.splitlines()
        for input_line, output_line in zip(lines, output, strict=True):
            record = json.loads(input_line)
            assert json.loads(output_line) == {
                "id": record["id"],
                "messages": build_messages(record)
                + [{"role": "assistant", "content": target_text(record)}],
            }
