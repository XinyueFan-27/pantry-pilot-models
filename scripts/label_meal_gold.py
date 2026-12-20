"""Draft gold labels for meal retrieval queries (D-024), restricted to the pooled candidates.

A chunk is relevant when it gives guidance that directly supports a suggestion for this meal's
known facts: its nutrition flags, the budget situation, or its food group. Claude drafts these
rules; Melody spot-checks a sample (see results/rag_eval/gold_spotcheck.csv).
"""
import json
import re
import sys

C = lambda n: f"card:myth_{n:03}:en"  # noqa: E731
FLAG_RULES = {
    "indulgent treat": [C(18), "DGA:0003"],
    "refined carbohydrate": [C(19), "DGA:0007", "DGA_SERVINGS:0005"],
    "vegetables fruits": ["DGA:0005", "DGA_SERVINGS:0003", "DGA_SERVINGS:0004", C(11)],
    "deep fried": [C(26), "DGA:0006"],
    "high fat": ["DGA:0006", C(12), "DGA_SERVINGS:0006"],
    "alcohol": ["DGA:0011", C(24)],
    "zero calorie drink": [C(13)],
    "sugar-sweetened beverage": ["DGA:0009", "DGA_SERVINGS:0008", C(14), "DGA:0008"],
    "dessert added sugar": ["DGA:0009", "DGA_SERVINGS:0008", "DGA:0008", C(18)],
    "added sugar food label": [C(23), "DGA:0009"],
    "low protein": ["DGA:0001", C(29), "DGA_SERVINGS:0001", C(25)],
}
FOOD_RULES = [
    (r"\b(pizza|spam|oreo|popcorn chicken|krispies|churros|knots|ramyeon|dr pepper|blizzard|half baked|cinnamon roll|potato skins)\b", [C(28), "DGA:0008"]),
    (r"\b(juice|smoothie)\b", [C(8)]),
    (r"\begg", ["SECTION:Egg proteins"]),
    (r"\bprotein (powder|shake)", ["SECTION:Protein blends", "SECTION:Milk proteins", "SECTION:Meat vs. plant", C(29)]),
    (r"\b(yogurt|milk|tzatziki|cheese)\b", ["DGA:0002", "DGA_SERVINGS:0002"]),
    (r"\b(kombucha)\b", [C(30), "DGA:0004"]),
    (r"\b(snack)\b", [C(16)]),
    (r"\b(chicken|beef|pork|turkey|tuna|shrimp|egg|chickpeas)\b", ["DGA:0001", "DGA_SERVINGS:0001"]),
]


def label(row: dict) -> list[str]:
    q = row["query"].lower()
    want = {cid for flag, ids in FLAG_RULES.items() if flag in q for cid in ids}
    for pattern, ids in FOOD_RULES:
        if re.search(pattern, q):
            want.update(ids)
    out = []
    for c in row["candidates"]:
        sec = c.get("section") or ""
        if c["id"] in want or any(w.startswith("SECTION:") and sec.startswith(w[8:]) for w in want):
            out.append(c["id"])
    return out


def main(pool_path: str, queries_path: str) -> None:
    pool = {r["id"]: r for r in map(json.loads, open(pool_path))}
    rows = [json.loads(line) for line in open(queries_path)]
    for r in rows:
        r["relevant"] = label({**r, "candidates": pool[r["id"]]["candidates"]})
    with open(queries_path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(sum(bool(r["relevant"]) for r in rows), "of", len(rows), "queries have gold;",
          sum(len(r["relevant"]) for r in rows) / len(rows), "per query")


if __name__ == "__main__":
    main(*sys.argv[1:3])
