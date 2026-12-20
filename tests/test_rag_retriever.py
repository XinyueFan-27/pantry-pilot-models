import numpy as np
import pytest
import yaml
from pantry_pilot_models.rag import load_config
from pantry_pilot_models.rag.corpus import card_chunks
from pantry_pilot_models.rag.normalize import detect_lang, normalize_en, normalize_zh
from pantry_pilot_models.rag.retriever import (
    BM25Index,
    DenseIndex,
    HybridRetriever,
    meal_query,
)


def test_normalize():
    assert detect_lang("中abcd") == "zh"
    assert detect_lang("中abcde") == "en"
    assert detect_lang("") == "en"
    assert normalize_en("The CARBS, carb and late-night midnight keto!") == [
        "carbohydrate"
    ] * 2 + ["night"] * 2 + ["ketogenic"]
    assert (
        normalize_en("soft drinks")
        == normalize_en("soda")
        == normalize_en("sugar-sweetened beverages")
    )
    assert normalize_en("eating skipped meals") == ["eat", "skip", "meal"]
    assert normalize_zh("晚上吃饭，KETO 20克") == ["晚上", "上吃", "吃饭", "keto", "20"]


DOCS = [
    dict(id=str(i), lang="en", kind="card", index_text=t, topics=[t])
    for i, t in enumerate(["carbs", "fat", "milk"])
]


def embed(texts):
    return np.array(
        [
            [1, 0]
            if t == "fat" or t.endswith("carb")
            else [0, 1]
            if t in ("carbs", "milk")
            else [0, 0]
            for t in texts
        ]
    )


def test_rrf_and_filter():
    assert BM25Index(DOCS).scores("carbohydrate").argmax() == 0
    r = HybridRetriever(DOCS, embed)
    hit = r.search("carb")[0]
    assert (hit["bm25_rank"], hit["dense_rank"]) == (1, 2)
    assert hit["score"] == pytest.approx(1 / 61 + 1 / 62)
    assert r.search("carb", topics=["fat"])[0]["chunk"]["id"] == "1"
    assert not r.search("carb", kinds=["guideline"])
    assert (
        HybridRetriever(DOCS, embed, mode="dense").search("carb")[0]["chunk"]["id"]
        == "1"
    )
    assert HybridRetriever(DOCS, mode="bm25").search("carb")[0]["chunk"]["id"] == "0"


def test_gate():
    r = HybridRetriever(DOCS, embed)
    assert r.best_hit("nothing") is None
    assert r.best_hit(
        "carb"
    )  # top dense passes even though fused winner has zero cosine
    assert r.best_hit("milk") is None
    assert r.best_hit("milk", min_bm25_score=0.1)
    assert r.best_hit("carb", topics=["milk"]) is None


def test_cache(tmp_path):
    seen = []

    def recording(texts):
        seen.extend(texts)
        return embed(texts)

    DenseIndex(DOCS, embed).save(tmp_path)
    index = DenseIndex.load(tmp_path, DOCS, recording, "prefix ")
    assert index.scores("carb").tolist() == [0, 1, 0]
    assert seen == ["prefix carb"]
    with pytest.raises(ValueError):
        DenseIndex.load(tmp_path, DOCS[::-1], embed)


def test_cards():
    with open(load_config()["cards"]) as f:
        docs = list(card_chunks(yaml.safe_load(f)))
    assert len(docs) == 60

    def fake(texts):
        return np.array(
            [[float("midnight" in t.lower() or "夜宵" in t), 0.1] for t in texts]
        )

    r = HybridRetriever(docs, fake)
    for lang, q in [
        ("en", "Do midnight snacks make you fat?"),
        ("zh", "吃夜宵是不是更容易长肉"),
    ]:
        hit = r.best_hit(q)["chunk"]
        assert hit["id"] == f"card:myth_001:{lang}"
        assert q in hit["index_text"] and q not in hit["text"]


@pytest.mark.parametrize("situation", ["over", "tight", "comfortable", "no_target"])
def test_meal(situation):
    q = meal_query(
        "Chocolate latte",
        dict(kcal=200, protein_g=9, carbs_g=30, fat_g=10),
        dict(situation=situation),
        "lunch",
    )
    assert q.startswith("Chocolate latte lunch")
    assert (
        "over daily calorie target, indulgent treat, next meal"
        if situation in ("over", "tight")
        else "fits budget"
    ) in q
    for flag in ["high fat healthy fats", "sugar-sweetened beverage added sugar", "dessert added sugar"]:
        assert flag in q
    # Drinks never get food-only flags.
    assert "low protein" not in q and "refined carbohydrate" not in q


def test_meal_food_flags():
    q = meal_query("french fries", dict(kcal=365, protein_g=4, carbs_g=48, fat_g=17), dict(situation="over"))
    assert "low protein add protein" in q and "deep fried cooking method" in q
    assert "refined carbohydrate whole grains" not in q and "high fat" not in q
    q = meal_query("white rice", dict(kcal=240, protein_g=5, carbs_g=53, fat_g=0), dict(situation="comfortable"))
    assert "refined carbohydrate whole grains" in q
    q = meal_query("whole wheat toast", dict(kcal=240, protein_g=5, carbs_g=53, fat_g=0), dict(situation="comfortable"))
    assert "refined carbohydrate" not in q
    q = meal_query("unsweetened green tea", dict(kcal=0, protein_g=0, carbs_g=0, fat_g=0), dict(situation="comfortable"))
    assert "zero calorie drink water" in q and "sugar-sweetened" not in q
    q = meal_query("chocolate protein shake", dict(kcal=200, protein_g=25, carbs_g=10, fat_g=3), dict(situation="comfortable"))
    assert "protein supplement" in q and "dessert" not in q and "sugar-sweetened" not in q
    q = meal_query("old fashioned cocktail", dict(kcal=180, protein_g=0, carbs_g=8, fat_g=0), dict(situation="over"))
    assert "alcohol drink less alcohol" in q and "sugar-sweetened" not in q


@pytest.mark.parametrize(
    "kcal,protein,carbs,fat", [(0, 0, 0, 0), (199, 9, 29, 9), (200, 10, 30, 9)]
)
def test_no_flags(kcal, protein, carbs, fat):
    assert (
        meal_query(
            "steak",
            dict(kcal=kcal, protein_g=protein, carbs_g=carbs, fat_g=fat),
            dict(situation="comfortable"),
        )
        == "steak fits budget"
    )


def test_build_and_reload_bilingual_index(tmp_path, monkeypatch):
    from pantry_pilot_models.rag import build_index, retriever

    cfg = load_config()
    cfg["index"] = str(tmp_path / "index")
    path = tmp_path / "rag.yaml"
    path.write_text(yaml.safe_dump(cfg))
    docs = DOCS + [dict(DOCS[0], id="zh", lang="zh", index_text="碳水")]
    monkeypatch.setattr(build_index, "build_corpus", lambda config: docs)
    monkeypatch.setattr(
        build_index, "sentence_transformer_embedder", lambda name: embed
    )
    monkeypatch.setattr(
        "sys.argv", ["build_index", "--config", str(path), "--models", "qwen3-0.6b"]
    )
    build_index.main()
    seen = []

    def record(texts):
        seen.extend(texts)
        return embed(texts)

    r = retriever.HybridRetriever(
        docs,
        record,
        cfg=cfg,
        models=dict.fromkeys(("en", "zh"), "qwen3-0.6b"),
        index_dir=cfg["index"],
    )
    assert r.search("碳水")[0]["chunk"]["id"] == "zh"
    assert r.search("carb")[0]["chunk"]["id"] == "0"
    assert len(seen) == 2 and all(q.startswith("Instruct:") for q in seen)


def test_evidence_point_card_and_guideline():
    from pantry_pilot_models.rag.retriever import evidence_point

    card = {"explain_en": "Fat loss follows a calorie deficit. Timing matters less.", "tip_en": "Plan a snack."}
    chunk = {"lang": "en", "card_id": "myth_001", "text": "Myth: Eating late makes you fat."}
    out = evidence_point(chunk, {"myth_001": card})
    assert out == "Fat loss follows a calorie deficit. Plan a snack." and "Myth" not in out
    long = {"lang": "en", "text": "One two three. " + "word " * 80}
    assert evidence_point(long, max_words=10) == "One two three."
