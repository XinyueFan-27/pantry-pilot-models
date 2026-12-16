import pytest

from pantry_pilot_models.data_gen import make_splits as ms

ACTIONS = ["replace", "clarify", "log_extra", "custom_dish", "summary"]


def record(i: int, batch: int, reviewed: bool = False) -> dict:
    return {"id": f"intent-b{batch:02d}-{i:03d}", "split": "train",
            "message": f"message {batch} {i}",
            "target": {"action": ACTIONS[i % len(ACTIONS)]},
            "meta": {"batch": f"batch_{batch:02d}", "reviewed": reviewed}}


def test_batch_number():
    assert ms.batch_number(record(1, 9)) == 9


def test_split_train_val_is_stratified_and_stable():
    rows = [record(i, 1) for i in range(100)]
    train, val = ms.split_train_val(rows)
    assert len(val) == 10 and len(train) == 90
    assert sorted(r["target"]["action"] for r in val) == sorted(ACTIONS * 2)
    assert ms.split_train_val(rows) == (train, val)


def test_make_splits_assigns_test_batches():
    rows = [record(i, 1) for i in range(20)] + [record(i, 9) for i in range(5)]
    splits = ms.make_splits(rows, {9})
    assert len(splits["test"]) == 5
    assert all(r["split"] == "test" for r in splits["test"])
    assert len(splits["train"]) + len(splits["val"]) == 20


def test_require_reviewed():
    rows = [record(i, 1) for i in range(10)] + [record(0, 9)]
    with pytest.raises(ValueError, match="not reviewed"):
        ms.make_splits(rows, {9}, require_reviewed=True)
    rows[-1]["meta"]["reviewed"] = True
    assert len(ms.make_splits(rows, {9}, require_reviewed=True)["test"]) == 1


def test_duplicates_across_splits_fail():
    rows = [record(i, 1) for i in range(10)] + [record(0, 9)]
    rows[-1]["message"] = rows[0]["message"]
    with pytest.raises(ValueError, match="duplicate"):
        ms.make_splits(rows, {9})
