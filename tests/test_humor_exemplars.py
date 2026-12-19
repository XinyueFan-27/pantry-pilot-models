import gzip
import json

from pantry_pilot_models.data_gen import humor_exemplars as hx


def test_candidates_filter_and_dedup(tmp_path):
    path = tmp_path / "dev.tsv.gz"
    lines = [
        "6\tWhat do you call a fake noodle? An impasta.",
        "6\tWhat do you call a fake noodle?   An impasta.",  # duplicate after normalising
        "2\tWhy did the cookie cry? Its mother was a wafer so long.",  # low score
        "7\tMy wife made a sandwich so bad that even the dog left.",  # blocked word
        "8\tThe bus was late again this morning and nobody cared at all.",  # not food
        "9\tbad",
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    rows = hx.read_rjokes(path)
    assert len(rows) == 6
    cands = hx.candidates(rows)
    assert [c["text"] for c in cands] == ["What do you call a fake noodle? An impasta."]
    assert cands[0]["id"] == "j00000" and cands[0]["score"] == 6


def test_screen_keeps_clean_funny_food_jokes():
    cands = [{"id": f"j{i}", "text": f"joke {i}", "score": 5} for i in range(4)]
    prompts = []

    def call(prompt):
        prompts.append(prompt)
        return [
            {"id": "j0", "family_friendly": True, "food_related": True, "funny": 4},
            {"id": "j1", "family_friendly": False, "food_related": True, "funny": 5},
            {"id": "j2", "family_friendly": True, "food_related": True, "funny": 2},
            {"id": "j3", "family_friendly": True, "food_related": True, "funny": 5},
        ]

    kept = hx.screen(cands, call)
    assert [c["id"] for c in kept] == ["j3", "j0"]
    assert json.dumps("joke 0")[1:-1] in prompts[0]
