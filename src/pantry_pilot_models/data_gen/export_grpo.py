"""Export train and validation intent splits for GRPO."""

import argparse
import json
from pathlib import Path

from pantry_pilot_models.harness.chat_format import build_messages, target_text
from pantry_pilot_models.harness.grpo_rewards import catalog_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("data/intent"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/intent/grpo"))
    args = parser.parse_args()
    if args.in_dir.resolve() == args.out_dir.resolve():
        parser.error("--in-dir and --out-dir must be different")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        filename = f"{split}.jsonl"
        count = 0
        with (
            (args.in_dir / filename).open(encoding="utf-8") as source,
            (args.out_dir / filename).open("w", encoding="utf-8") as output,
        ):
            for line in source:
                if line.strip():
                    record = json.loads(line)
                    example = {
                        "id": record["id"],
                        "prompt": build_messages(record),
                        "target": target_text(record),
                        "allowed_ids": catalog_ids(record),
                        "action": record["target"]["action"],
                    }
                    output.write(json.dumps(example, ensure_ascii=False) + "\n")
                    count += 1
        print(f"{split}: {count}")


if __name__ == "__main__":
    main()
