"""Merge clean intent batches into train/val/test files (D-008, D-011).

Usage:
    uv run python -m pantry_pilot_models.data_gen.make_splits [--require-reviewed]

Reads data/intent/clean/batch_NN.jsonl. Batches listed under `batches.test` in the generation
plan become the test split; the rest are split into train and val, stratified by action, with
a fixed seed. Writes data/intent/{train,val,test}.jsonl and a small sample of train examples
to data/samples/intent_samples.jsonl (the only part that goes into git).
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from pantry_pilot_models.data_gen.validate_intents import load_plan, normalize_message

CLEAN_DIR = Path("data/intent/clean")
OUT_DIR = Path("data/intent")
SAMPLE_PATH = Path("data/samples/intent_samples.jsonl")
VAL_SHARE = 0.1
SAMPLE_SIZE = 20
SEED = 13


def batch_number(record: dict) -> int:
    """Batch number from meta.batch, e.g. 'batch_09' -> 9."""
    return int(record["meta"]["batch"].rsplit("_", 1)[-1])


def split_train_val(records: list[dict], val_share: float = VAL_SHARE,
                    seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Stratified by action: about val_share of each action goes to val."""
    by_action: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_action[record["target"]["action"]].append(record)
    rng = random.Random(seed)
    train, val = [], []
    for action in sorted(by_action):
        group = sorted(by_action[action], key=lambda r: r["id"])
        rng.shuffle(group)
        n_val = round(len(group) * val_share)
        val += group[:n_val]
        train += group[n_val:]
    return sorted(train, key=lambda r: r["id"]), sorted(val, key=lambda r: r["id"])


def make_splits(records: list[dict], test_batches: set[int],
                require_reviewed: bool = False) -> dict[str, list[dict]]:
    """Assign every record to train, val or test and set its split field."""
    test = [r for r in records if batch_number(r) in test_batches]
    if require_reviewed and (unreviewed := [r["id"] for r in test if not r["meta"]["reviewed"]]):
        raise ValueError(f"{len(unreviewed)} test examples are not reviewed, e.g. {unreviewed[0]}")
    train, val = split_train_val([r for r in records if batch_number(r) not in test_batches])
    splits = {"train": train, "val": val, "test": sorted(test, key=lambda r: r["id"])}
    for name, rows in splits.items():
        for row in rows:
            row["split"] = name
    keys = [normalize_message(r["message"]) for rows in splits.values() for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate messages across splits")
    return splits


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require-reviewed", action="store_true",
                        help="fail if any test example has meta.reviewed false (D-011)")
    args = parser.parse_args(argv)

    records = [json.loads(line) for path in sorted(CLEAN_DIR.glob("batch_*.jsonl"))
               for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    splits = make_splits(records, set(load_plan()["batches"]["test"]), args.require_reviewed)
    for name, rows in splits.items():
        _write_jsonl(OUT_DIR / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)}")
    sample = random.Random(SEED).sample(splits["train"], min(SAMPLE_SIZE, len(splits["train"])))
    _write_jsonl(SAMPLE_PATH, sorted(sample, key=lambda r: r["id"]))
    print(f"sample: {len(sample)} -> {SAMPLE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
