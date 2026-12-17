import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from pantry_pilot_models.data_gen.export_grpo import main
from pantry_pilot_models.harness.chat_format import build_messages, target_text
from pantry_pilot_models.harness.grpo_rewards import (
    GRPO_REWARD_FUNCS,
    GRPO_REWARD_WEIGHTS,
    catalog_ids,
    date_reward,
    grounding_reward,
    recipe_reward,
)
from pantry_pilot_models.harness.rewards import total_reward

SAMPLES = [
    json.loads(line)
    for line in (Path(__file__).resolve().parents[1] / "data/samples/intent_samples.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]


@pytest.mark.parametrize("record", SAMPLES, ids=[record["id"] for record in SAMPLES])
def test_gold_rewards(record: dict) -> None:
    text = target_text(record)
    target = record["target"]
    allowed = catalog_ids(record)
    assert target["recipe_id"] is None or target["recipe_id"] in allowed
    assert total_reward(text, target) == 1.0
    assert grounding_reward(text, allowed) == 0.0
    assert date_reward(text, target) == 0.2
    assert recipe_reward(text, target) == 0.2


def test_catalog_ids() -> None:
    record = {"context": {
        "catalog": [{"id": "b"}],
        "current_meals": [{"recipe_id": "a"}, {"recipe_id": "b"}, {"recipe_id": None}],
    }}
    assert catalog_ids(record) == ["a", "b"]


def test_reward_errors() -> None:
    record = SAMPLES[0]
    target = record["target"]
    allowed = catalog_ids(record)
    assert grounding_reward(json.dumps({**target, "recipe_id": "made-up:dish"}), allowed) == -0.5
    assert grounding_reward(json.dumps({**target, "recipe_id": None}), allowed) == 0.0
    assert grounding_reward("invalid", allowed) == 0.0
    assert date_reward("invalid", target) == 0.0
    assert recipe_reward("invalid", target) == 0.0
    day = date.fromisoformat(target["date"])
    wrong_day = (day + timedelta(days=1)).isoformat()
    assert date_reward(json.dumps({**target, "date": wrong_day}), target) == 0.0
    assert date_reward(target_text(record), {**target, "date": day}) == 0.2
    assert recipe_reward(json.dumps({**target, "recipe_id": "made-up:dish"}), target) == 0.0


@pytest.mark.parametrize("conversational", [False, True])
def test_trl_wrappers(conversational: bool) -> None:
    record = SAMPLES[0]
    gold = target_text(record)
    completions = [gold, "invalid"]
    if conversational:
        completions = [[{"role": "assistant", "content": text}] for text in completions]
    assert GRPO_REWARD_WEIGHTS == [1.0] * 4
    for wrapper, expected in zip(GRPO_REWARD_FUNCS, [1.0, 0.0, 0.2, 0.2], strict=True):
        scores = wrapper(completions, target=[gold, gold], allowed_ids=[catalog_ids(record)] * 2)
        assert scores == [expected, 0.0]
        assert all(isinstance(score, float) for score in scores)


def test_export_grpo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    (source / "test.jsonl").write_text("invalid JSON", encoding="utf-8")
    splits = {"train": SAMPLES[:2], "val": SAMPLES[2:3]}
    for split, records in splits.items():
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
    monkeypatch.setattr("sys.argv", ["export_grpo", "--in-dir", str(source), "--out-dir", str(output)])
    main()
    assert capsys.readouterr().out.splitlines() == ["train: 2", "val: 1"]
    assert {path.name for path in output.iterdir()} == {"train.jsonl", "val.jsonl"}
    for split, records in splits.items():
        rows = (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(row) for row in rows] == [
            {
                "id": record["id"],
                "prompt": build_messages(record),
                "target": target_text(record),
                "allowed_ids": catalog_ids(record),
                "action": record["target"]["action"],
            }
            for record in records
        ]
