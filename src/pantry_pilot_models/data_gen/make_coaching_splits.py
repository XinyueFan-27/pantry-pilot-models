"""Create deterministic coaching splits stratified by category."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

from .make_splits import _write_jsonl
from .validate_coaching import category_of
from .validate_intents import _read_jsonl


def _quotas(counts: dict[str, int], size: int) -> dict[str, int]:
    total = sum(counts.values())
    quotas = {name: count * size // total for name, count in counts.items()}
    order = sorted(counts, key=lambda name: (-(counts[name] * size % total), name))
    for name in order[:size - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def make_splits(records: list[dict], *, require_reviewed: bool = False) -> dict[str, list[dict]]:
    if len(records) < 300:
        raise ValueError("At least 300 records are needed for 200 test and 100 validation rows")
    grouped = defaultdict(list)
    for record in records:
        grouped[category_of(record)].append(record)
    counts = {name: len(rows) for name, rows in grouped.items()}
    test = _quotas(counts, 200)
    val = _quotas({name: count - test[name] for name, count in counts.items()}, 100)
    splits = {"train": [], "val": [], "test": []}
    rng = Random(13)
    for name in sorted(grouped):
        rows = grouped[name]
        rng.shuffle(rows)
        test_end = test[name]
        val_end = test_end + val[name]
        for split, subset in (
            ("test", rows[:test_end]), ("val", rows[test_end:val_end]), ("train", rows[val_end:]),
        ):
            splits[split].extend({**record, "split": split} for record in subset)
    if require_reviewed:
        missing = [row["id"] for row in splits["test"] if row["meta"].get("reviewed") is not True]
        if missing:
            raise ValueError(f"{len(missing)} test records need review (first: {missing[0]})")
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", type=Path,
                        default=Path("data/coaching/clean/coaching.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/coaching"))
    parser.add_argument("--samples", type=Path, default=Path("data/samples/coaching_samples.jsonl"))
    parser.add_argument("--require-reviewed", action="store_true")
    args = parser.parse_args(argv)
    try:
        splits = make_splits(_read_jsonl(args.input), require_reviewed=args.require_reviewed)
    except ValueError as error:
        parser.error(str(error))
    for name, rows in splits.items():
        _write_jsonl(args.out_dir / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)}")
    _write_jsonl(args.samples, splits["train"][:20])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
