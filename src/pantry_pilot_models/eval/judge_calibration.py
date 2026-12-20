"""Sample HaHackathon rows, run GLM calibration, and report judge-human correlations."""

import argparse
import csv
import json
import random
from pathlib import Path

from .coaching_judge import add_run_options, make_judge, append_row, pending_rows, read_jsonl
from .judge_prompts import humor_calibration_prompt, parse_calibration
from .judge_stats import spearman

DATA = Path("data/external/hahackathon")
OUTPUT = Path("results/judge_calibration")


def sample_rows(path: Path) -> list[dict]:
    """Select 250 humor-stratified rows, then 50 remaining rows by offense."""
    bins = [[] for _ in range(5)]
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            humor = float(row["humor_rating"]) if row["is_humor"] == "1" else 0.0
            index = next(i for i, upper in enumerate((0, 1, 2, 3, 5)) if humor <= upper)
            bins[index].append({
                "id": row["id"], "text": row["text"], "humor_rating": humor,
                "offense_rating": float(row["offense_rating"]),
            })
    if sum(map(len, bins)) < 300:
        raise ValueError("Calibration sampling requires at least 300 rows")
    rng = random.Random(13)
    selected, remainder = [], []
    for group in bins:
        rng.shuffle(group)
        selected.extend(group[:50])
        remainder.extend(group[50:])
    # Spread any shortfall across the bins that still have available rows.
    index = 50
    while len(selected) < 250:
        for group in bins:
            if index < len(group) and len(selected) < 250:
                selected.append(group[index])
        index += 1
    ids = {row["id"] for row in selected}
    ranked = sorted(remainder, key=lambda row: (-row["offense_rating"], row["id"]))
    selected.extend([row for row in ranked if row["id"] not in ids][:50])
    return selected


def _run(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.out) if args.out.exists() else []
    judge = make_judge(args.judge, args.model, args.rpm)
    for sample in pending_rows(read_jsonl(args.sample), rows, args.limit):
        prompt = humor_calibration_prompt(sample["text"])
        if args.dry_run:
            print(json.dumps(prompt, ensure_ascii=False, indent=2))
            return
        raw = judge(prompt)
        rating = parse_calibration(raw)
        if rating is None:
            # Judges may refuse offensive jokes; keep the row so the report counts it, not crash.
            append_row(args.out, {"id": sample["id"], "humor": None, "offense": None, "raw": raw})
            continue
        append_row(args.out, {"id": sample["id"], **rating, "raw": raw})
    if args.dry_run:
        print("No pending calibration item to judge.")


def calibration_report(sample: list[dict], paths: list[Path]) -> dict:
    """Match the sample and each judge's ratings by ID."""
    humans = {str(row["id"]): row for row in sample}
    report = {}
    for path in paths:
        ratings = {str(row["id"]): row for row in read_jsonl(path)}
        pairs = [
            (humans[key], row) for key, row in ratings.items()
            if key in humans and row.get("humor") is not None and row.get("offense") is not None
        ]
        report[str(path)] = {
            "n": len(pairs),
            "unparsed": sum(1 for row in ratings.values() if row.get("humor") is None),
            "humor_spearman": spearman(
                [human["humor_rating"] for human, _ in pairs], [row["humor"] for _, row in pairs],
            ),
            "offense_spearman": spearman(
                [human["offense_rating"] for human, _ in pairs], [row["offense"] for _, row in pairs],
            ),
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("--dev", action="store_true", help="Use dev.csv for prompt tuning only")
    sample.add_argument("--csv", type=Path)
    sample.add_argument("--out", type=Path, default=OUTPUT / "sample.jsonl")
    run = commands.add_parser("run")
    run.add_argument("--sample", type=Path, default=OUTPUT / "sample.jsonl")
    run.add_argument("--out", type=Path, help="Default: results/judge_calibration/<judge>.jsonl")
    add_run_options(run)
    report = commands.add_parser("report")
    report.add_argument("--sample", type=Path, default=OUTPUT / "sample.jsonl")
    report.add_argument("--ratings", type=Path, nargs="+", action="extend", required=True)
    report.add_argument("--out", type=Path, default=OUTPUT / "report.json")
    args = parser.parse_args(argv)
    if args.command == "run":
        args.out = args.out or OUTPUT / f"{args.judge}.jsonl"
        _run(args)
        return
    if args.command == "sample":
        rows = sample_rows(args.csv or DATA / ("dev.csv" if args.dev else "test.csv"))
        output = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    else:
        output = json.dumps(calibration_report(read_jsonl(args.sample), args.ratings), indent=2) + "\n"
        print(output, end="")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
