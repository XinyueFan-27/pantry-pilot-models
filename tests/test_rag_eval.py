import math
import pytest
from pantry_pilot_models.eval.rag_eval import (
    evaluate,
    pool,
    ranking_metrics,
    show_metrics,
)
from pantry_pilot_models.rag import read_rows
from pantry_pilot_models.rag.retriever import HybridRetriever


def test_metrics():
    hits = [{"chunk": {"id": str(i), "card_id": f"c{i}"}} for i in range(1, 12)]
    scores = ranking_metrics(hits, ["c2", "4", "11"])
    assert scores == pytest.approx(
        {
            "Recall@1": 0,
            "Recall@3": 1 / 3,
            "Recall@5": 2 / 3,
            "MRR@10": 0.5,
            "nDCG@5": (1 / math.log2(3) + 1 / math.log2(5))
            / (1 + 1 / math.log2(3) + 0.5),
        }
    )
    assert ranking_metrics(hits, ["11"])["MRR@10"] == 0
    assert ranking_metrics(hits, ["10"])["MRR@10"] == 0.1
    assert show_metrics(
        [True, True, False, False], [True, False, True, True]
    ) == pytest.approx({"precision": 1 / 3, "recall": 1 / 2, "F1": 0.4})


def test_pool_and_groups(tmp_path):
    docs = [dict(id="1", card_id="a", lang="en", kind="card", index_text="oatmeal")]
    r = HybridRetriever(docs, mode="bm25", min_bm25_score=0.01)
    queries = [
        dict(id="q", query="oatmeal", lang="en", type="meal", relevant=["a"]),
        dict(id="x", query="weather", lang="en", type="none", relevant=[]),
    ]
    path = tmp_path / "pool.jsonl"
    rows = pool(queries, {"one": r, "two": r}, path=path)
    assert rows == read_rows(path)
    assert rows[0]["candidates"] == docs and not rows[1]["candidates"]
    metrics = evaluate(queries, r)
    assert (
        metrics["all"]["Recall@1"]
        == metrics["meal"]["MRR@10"]
        == metrics["all"]["F1"]
        == 1
    )
    assert metrics["none"]["Recall@1"] is None
