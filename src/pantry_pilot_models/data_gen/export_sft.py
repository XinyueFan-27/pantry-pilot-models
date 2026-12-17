"""Export intent splits as chat JSONL. The test split is for evaluation only."""

import argparse
import json
from pathlib import Path

from pantry_pilot_models.harness.chat_format import to_sft_example


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("data/intent"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/intent/sft"))
    args = parser.parse_args()
    if args.in_dir.resolve() == args.out_dir.resolve():
        parser.error("--in-dir and --out-dir must be different")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        filename = f"{split}.jsonl"
        count = 0
        with (
            (args.in_dir / filename).open(encoding="utf-8") as source,
            (args.out_dir / filename).open("w", encoding="utf-8") as output,
        ):
            for line in source:
                if line.strip():
                    example = to_sft_example(json.loads(line))
                    output.write(json.dumps(example, ensure_ascii=False) + "\n")
                    count += 1
        print(f"{split}: {count}")


if __name__ == "__main__":
    main()
