"""Export coaching chat datasets. Test exports are for evaluation only."""

import argparse
from pathlib import Path

from pantry_pilot_models.harness.coaching_format import to_sft_example

from .make_splits import _write_jsonl
from .validate_intents import _read_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("data/coaching"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/coaching/sft"))
    args = parser.parse_args(argv)
    for split in ("train", "val", "test"):
        rows = _read_jsonl(args.in_dir / f"{split}.jsonl")
        _write_jsonl(args.out_dir / f"{split}.jsonl", [to_sft_example(row) for row in rows])
        print(f"{split}: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
