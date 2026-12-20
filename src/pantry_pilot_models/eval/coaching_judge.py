"""Run a resumable judge evaluation (GLM or Claude) of coaching predictions."""

import argparse
import json
import os
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError

from . import judge_stats
from .judge_prompts import (
    CRITERIA, DIMENSIONS, pairwise_prompt, parse_pairwise, parse_rating, rating_prompt, reply_view,
)

ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
DEFAULT_MODEL = "glm-4.7-flash"
DEFAULT_MODELS = {"glm": DEFAULT_MODEL, "claude": "claude-haiku-5-5"}


def load_env_key(name: str, env_path: Path = Path(".env")) -> str:
    """Read a named key from the environment or a local dotenv file."""
    key = os.getenv(name, "").strip()
    if key:
        return key
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            variable, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and variable.strip() == name:
                key = value.strip().strip("'\"")
                if key:
                    return key
    raise RuntimeError(f"Missing {name} in environment or .env")


def _zhipu_key() -> str:
    """Melody's .env uses ZHIPUAI_API_KEY (the zhipuai SDK name); accept either spelling."""
    try:
        return load_env_key("ZHIPU_API_KEY")
    except RuntimeError:
        return load_env_key("ZHIPUAI_API_KEY")


class GLMJudge:
    """Rate-limit all attempts, including up to four retries per request."""

    def __init__(self, model: str, rpm: int):
        self.model = model
        self.interval = 60 / rpm
        self.next_request = 0.0
        self.key = None

    def __call__(self, messages: list[dict]) -> str:
        if self.key is None:
            self.key = _zhipu_key()
        request = urllib.request.Request(
            ENDPOINT,
            data=json.dumps({
                "model": self.model, "messages": messages, "temperature": 0,
            }).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(5):
            delay = self.next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_request = time.monotonic() + self.interval
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    return json.load(response)["choices"][0]["message"]["content"]
            except HTTPError as exc:
                code = exc.code
                exc.close()
                if attempt == 4 or (code != 429 and not 500 <= code <= 599):
                    raise RuntimeError(f"GLM request failed with HTTP {code}") from None
                time.sleep(2 ** attempt)
        raise AssertionError("Unreachable retry state")


class ClaudeJudge:
    """Claude judge via the official SDK (optional `eval` dependency group).

    Thinking is disabled (allowed on Claude Haiku 5.5 at effort high or below) to keep cost and
    latency low; temperature is not sent because current models reject non-default sampling.
    A refusal returns "" so the caller records an unparseable verdict instead of crashing.
    """

    def __init__(self, model: str, rpm: int):
        self.model = model
        self.interval = 60 / rpm
        self.next_request = 0.0
        self.client = None

    def __call__(self, messages: list[dict]) -> str:
        if self.client is None:
            import anthropic  # noqa: PLC0415  (optional dependency, only needed for this judge)

            self.client = anthropic.Anthropic(
                api_key=load_env_key("ANTHROPIC_API_KEY"), max_retries=6,
            )
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_request = time.monotonic() + self.interval
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            thinking={"type": "disabled"},
            system=system,
            messages=turns,
        )
        if response.stop_reason == "refusal":
            return ""
        return "".join(block.text for block in response.content if block.type == "text")


def make_judge(name: str, model: str | None, rpm: int):
    """Build the judge callable named on the command line."""
    model = model or DEFAULT_MODELS[name]
    return ClaudeJudge(model, rpm) if name == "claude" else GLMJudge(model, rpm)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")


def pending_rows(records: list[dict], completed: list[dict], limit: int | None) -> Iterator[dict]:
    """Yield at most limit previously unprocessed IDs in input order."""
    seen = {str(row["id"]) for row in completed}
    count = 0
    for record in records:
        if str(record["id"]) in seen:
            continue
        if limit is not None and count >= limit:
            break
        seen.add(str(record["id"]))
        count += 1
        yield record


def resolve_pairwise(
    ab: dict, ba: dict, label_a: str, label_b: str,
) -> tuple[dict, dict]:
    """Resolve votes after mapping the two position orders back to model labels."""
    forward = {"A": label_a, "B": label_b, "tie": "tie"}
    reverse = {"A": label_b, "B": label_a, "tie": "tie"}
    resolved, consistent = {}, {}
    for key in CRITERIA:
        left, right = forward[ab[key]], reverse[ba[key]]
        consistent[key] = left == right
        resolved[key] = left if consistent[key] else "tie"
    return resolved, consistent


def _verdict(raw: str, parser, item_id: str) -> dict:
    verdict = parser(raw)
    if verdict is None:
        raise RuntimeError(f"Unparseable judge verdict for {item_id}; rerun to resume")
    return verdict


def _pairwise(record: dict, a: dict | None, b: dict | None, args, judge) -> dict:
    if a is None or b is None:
        winner = "tie"
        if a is not None:
            winner = args.label_a
        elif b is not None:
            winner = args.label_b
        return {
            "raw_ab": None, "raw_ba": None, "ab": None, "ba": None,
            "verdict": dict.fromkeys(CRITERIA, winner),
            "consistent": dict.fromkeys(CRITERIA, True),
            "valid_a": a is not None, "valid_b": b is not None,
        }
    raw_ab = judge(pairwise_prompt(record, a, b))
    ab = _verdict(raw_ab, parse_pairwise, record["id"])
    raw_ba = judge(pairwise_prompt(record, b, a))
    ba = _verdict(raw_ba, parse_pairwise, record["id"])
    resolved, consistent = resolve_pairwise(ab, ba, args.label_a, args.label_b)
    return dict(raw_ab=raw_ab, raw_ba=raw_ba, ab=ab, ba=ba, verdict=resolved,
                consistent=consistent, valid_a=True, valid_b=True)


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge", choices=sorted(DEFAULT_MODELS), default="glm")
    parser.add_argument("--model", default=None, help="Defaults per judge: " + str(DEFAULT_MODELS))
    parser.add_argument("--rpm", type=_positive, default=20)
    parser.add_argument("--limit", type=_positive)
    parser.add_argument("--dry-run", action="store_true")


def _predictions(path: Path) -> dict:
    return {str(row["id"]): reply_view(row["prediction"]) for row in read_jsonl(path)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pairwise = commands.add_parser("pairwise")
    rate = commands.add_parser("rate")
    for command in (pairwise, rate):
        command.add_argument("--records", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        add_run_options(command)
    for position in ("a", "b"):
        pairwise.add_argument(f"--{position}", type=Path, required=True)
        pairwise.add_argument(f"--label-{position}", required=True)
    rate.add_argument("--preds", type=Path, required=True)
    rate.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    compare = args.command == "pairwise"
    if compare and (args.label_a == args.label_b or "tie" in (args.label_a, args.label_b)):
        parser.error("Pairwise labels must be distinct and cannot equal 'tie'")
    first = _predictions(args.a if compare else args.preds)
    second = _predictions(args.b) if compare else {}
    rows = read_jsonl(args.out) if args.out.exists() else []
    judge = make_judge(args.judge, args.model, args.rpm)
    for record in pending_rows(read_jsonl(args.records), rows, args.limit):
        item_id = str(record["id"])
        a, b = first.get(item_id), second.get(item_id)
        if args.dry_run:
            if a is not None and (not compare or b is not None):
                prompt = pairwise_prompt(record, a, b) if compare else rating_prompt(record, a)
                print(json.dumps(prompt, ensure_ascii=False, indent=2))
                return
            continue
        if compare:
            outcome = _pairwise(record, a, b, args, judge)
            outcome.update(label_a=args.label_a, label_b=args.label_b)
        elif a is None:
            rating = {**dict.fromkeys(DIMENSIONS, 1), "reason": "Invalid or missing reply."}
            outcome = dict(label=args.label, **rating, raw=None, valid=False)
        else:
            raw = judge(rating_prompt(record, a))
            outcome = dict(label=args.label, **_verdict(raw, parse_rating, item_id), raw=raw,
                           valid=True)
        row = {"id": record["id"], **outcome}
        append_row(args.out, row)
        rows.append(row)
    if args.dry_run:
        print("No pending item with valid replies to judge.")
        return
    summary = (judge_stats.pairwise_summary(rows, args.label_a, args.label_b) if compare
               else judge_stats.rating_summary(rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
