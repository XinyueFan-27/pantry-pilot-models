"""Build a small set of clean food jokes from the r/Jokes dataset (D-017).

The jokes are comic-timing references for the coaching replies prompt only; they are never
training data. The r/Jokes data (Weller & Seppi, LREC 2020) is under the Reddit terms, so it
stays in gitignored data/external/ and is not redistributed.

    uv run python -m pantry_pilot_models.data_gen.humor_exemplars
"""

import argparse
import gzip
import json
from pathlib import Path
import re
from urllib.request import urlopen

from pantry_pilot_models.harness.safety import check_safety

RJOKES_URL = "https://raw.githubusercontent.com/orionw/rJokesData/master/data/{name}"
RJOKES_FILES = ("train.tsv.gz", "dev.tsv.gz", "test.tsv.gz")
DEFAULT_RAW_DIR = Path("data/external/rjokes")
DEFAULT_OUT = Path("data/external/humor/food_jokes.jsonl")

FOOD_WORDS = (
    "pizza burger cheeseburger taco burrito sandwich salad cake cupcake cookie cookies donut "
    "doughnut bacon egg eggs cheese bread toast pasta spaghetti noodle noodles soup sushi rice "
    "potato potatoes fries chips chocolate candy coffee tea latte banana apple orange lemon "
    "avocado broccoli carrot vegetable vegetables veggies kale steak chicken pancake pancakes "
    "waffle cereal yogurt muffin bagel pie snack snacks dessert breakfast lunch dinner calorie "
    "calories gym nutella peanut butter sauce ketchup mustard pickle cucumber tomato onion "
    "garlic grape grapes smoothie protein tofu ramen dumpling brownie popcorn pretzel soda "
    "juice milk lettuce spinach mushroom fridge oven chef kitchen restaurant waiter menu"
).split()
FOOD_RE = re.compile(r"\b(?:%s)\b|\bice cream\b" % "|".join(FOOD_WORDS), re.I)

# A coarse first pass; the LLM screen below does the real family-friendly check.
BLOCK_WORDS = (
    "sex sexy penis vagina dick cock pussy boob boobs tits ass fuck fucking shit bitch whore "
    "slut rape nigg fag gay lesbian jew jews jewish muslim islam arab mexican mexicans racist "
    "blonde wife husband girlfriend boyfriend hooker prostitute porn virgin condom orgasm nazi "
    "nazis hitler holocaust slave slaves abortion cancer suicide kill murder fat obese weight "
    "ugly anorexic bulimic midget retard god jesus priest nun pope drunk crack cocaine weed "
    "nude naked horny erection balls dildo dildos oral testicle testicles cannibal cannibals "
    "die died dies dead death dying hospital terrorist bomb gun shoot trump obama clinton "
    "black white asian chinese indian african starving starve poor homeless orphan kid kids "
    "child children baby babies toilet poop fart farted diarrhea vomit puke period pregnant "
    "stripper cum sperm lick suck blow blown swallow beer vodka wine whiskey alcohol stoned "
    "meth heroin drug drugs cop cops police prison jail redneck polish irish french german "
    "russian italian religion bible church allah hindu catholic amish disabled deaf blind "
    "wheelchair dwarf trans women woman girl girls lady ladies mother mom dad grandma divorce"
).split()
BLOCK_RE = re.compile(r"\b(?:%s)\b|fuck|shit|butt|asshole|porn|sex|suicid|tide pod" % "|".join(BLOCK_WORDS), re.I)

SCREEN_PROMPT = """You are screening jokes to use as comic-timing examples for a friendly nutrition app.
For each joke, answer:
- family_friendly: true only if a general audience at work would find it inoffensive (no sex, slurs, stereotypes, violence, death, drugs, body shaming, dieting shame).
- food_related: true if the joke is about food, drink, cooking or eating.
- funny: 1-5, how well the joke lands (wordplay or a clean punchline scores high).
Return only a JSON array of {{"id", "family_friendly", "food_related", "funny"}}.

Jokes:
{items}"""


def read_rjokes(path: Path) -> list[tuple[int, str]]:
    """Rows of (score, text); the score is the dataset's log-scaled upvote label."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            score, _, text = line.rstrip("\n").partition("\t")
            if score.isdigit() and text:
                rows.append((int(score), " ".join(text.split())))
    return rows


def keep_candidate(score: int, text: str, *, min_score: int = 4) -> bool:
    words = len(text.split())
    return (
        score >= min_score and 6 <= words <= 30 and text.isascii()
        and "http" not in text.lower() and "edit:" not in text.lower()
        and bool(FOOD_RE.search(text)) and not BLOCK_RE.search(text) and not check_safety(text)
    )


def candidates(rows: list[tuple[int, str]], *, min_score: int = 4) -> list[dict]:
    seen, out = set(), []
    for score, text in sorted(rows, key=lambda row: -row[0]):
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if key not in seen and keep_candidate(score, text, min_score=min_score):
            seen.add(key)
            out.append({"id": f"j{len(out):05d}", "text": text, "score": score})
    return out


def screen(cands: list[dict], call, *, batch_size: int = 50, min_funny: int = 3) -> list[dict]:
    """Keep jokes the LLM marks family-friendly and food-related, with funny >= min_funny.

    `call(prompt) -> list[dict]` returns the parsed JSON array.
    """
    kept = []
    for start in range(0, len(cands), batch_size):
        batch = cands[start:start + batch_size]
        items = json.dumps([{"id": c["id"], "joke": c["text"]} for c in batch], indent=1)
        verdicts = {v.get("id"): v for v in call(SCREEN_PROMPT.format(items=items))
                    if isinstance(v, dict)}
        for cand in batch:
            verdict = verdicts.get(cand["id"]) or {}
            funny = verdict.get("funny")
            if (verdict.get("family_friendly") is True and verdict.get("food_related") is True
                    and isinstance(funny, int) and funny >= min_funny):
                kept.append({**cand, "funny": funny})
    return sorted(kept, key=lambda c: (-c["funny"], -c["score"]))


def _download(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in RJOKES_FILES:
        path = raw_dir / name
        if not path.exists():
            with urlopen(RJOKES_URL.format(name=name), timeout=120) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths


def _gemini_call(config_path: Path, rpm: float):
    from . import coaching_generate as gen

    model = str(gen._load_config(config_path)["model"])
    key = gen.load_gemini_api_key()
    limiter = gen.RateLimiter(rpm)

    def call(prompt: str) -> list[dict]:
        return gen.request_json_array(prompt, call_fn=gen.call_gemini, model=model,
                                      temperature=0.0, api_key=key, rate_limiter=limiter)
    return call


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=Path("configs/coaching_generation.yaml"))
    parser.add_argument("--max-candidates", type=int, default=600)
    parser.add_argument("--keep", type=int, default=250)
    parser.add_argument("--rpm", type=float, default=30)
    args = parser.parse_args(argv)

    rows = [row for path in _download(args.raw_dir) for row in read_rjokes(path)]
    cands = candidates(rows)[: args.max_candidates]
    print(f"r/Jokes rows: {len(rows)}; lexical candidates kept: {len(cands)}")
    kept = screen(cands, _gemini_call(args.config, args.rpm))[: args.keep]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} jokes to {args.out}")
    for row in kept[:5]:
        print(f"  [{row['funny']}] {row['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
