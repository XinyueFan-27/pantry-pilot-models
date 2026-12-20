"""Use --pool to prepare judgments, then rerun with labeled --queries."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from ..rag import CONFIG, load_config, read_rows, write_rows
from ..rag.retriever import HybridRetriever


def ranking_metrics(hits: list[dict], relevant: list[str]) -> dict[str, float]:
    """Macro-average these over queries with at least one relevant item."""
    targets = set(relevant)
    found = set()
    ranks = []
    for rank, hit in enumerate(hits[:10], 1):
        chunk = hit["chunk"]
        key = chunk["id"] if chunk["id"] in targets else chunk.get("card_id")
        if key in targets and key not in found:
            found.add(key)
            ranks.append(rank)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(5, len(targets)) + 1))
    dcg = sum(1 / math.log2(i + 1) for i in ranks if i <= 5)
    return {
        **{
            f"Recall@{k}": sum(i <= k for i in ranks) / max(1, len(targets))
            for k in (1, 3, 5)
        },
        "MRR@10": 1 / ranks[0] if ranks else 0.0,
        "nDCG@5": dcg / ideal if ideal else 0.0,
    }


def show_metrics(labels: list[bool], shown: list[bool]) -> dict[str, float]:
    tp = sum(a and b for a, b in zip(labels, shown, strict=True))
    return dict(
        precision=tp / max(1, sum(shown)),
        recall=tp / max(1, sum(labels)),
        F1=2 * tp / max(1, sum(labels) + sum(shown)),
    )


def evaluate(queries: list[dict], retriever: HybridRetriever) -> dict:
    rows = []
    for q in queries:
        args = dict(query=q["query"], lang=q["lang"])
        metrics = (
            ranking_metrics(retriever.search(k=10, **args), q["relevant"])
            if q["relevant"]
            else None
        )
        rows.append((q["type"], metrics, retriever.best_hit(**args) is not None))
    result = {}
    for group in ["all", *sorted({q["type"] for q in queries})]:
        subset = [(m, s) for t, m, s in rows if group == "all" or group == t]
        positives = [m for m, _ in subset if m]
        ranking = {
            key: mean(m[key] for m in positives) if positives else None
            for key in ranking_metrics([], [])
        }
        result[group] = dict(
            n=len(subset),
            positives=len(positives),
            **ranking,
            **show_metrics([bool(m) for m, _ in subset], [s for _, s in subset]),
        )
    return result


def pool(
    queries: list[dict],
    retrievers: dict[str, HybridRetriever],
    k: int = 10,
    path: str | Path = "data/rag/eval_pool.jsonl",
) -> list[dict]:
    rows = []
    for q in queries:
        candidates = {}
        for retriever in retrievers.values():
            for hit in retriever.search(q["query"], lang=q["lang"], k=k):
                chunk = hit["chunk"]
                candidates[chunk["id"]] = chunk
        rows.append({**q, "candidates": list(candidates.values())})
    write_rows(path, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--queries")
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--modes", default="bm25,dense,hybrid")
    parser.add_argument(
        "--model", help="Use a multilingual model key in place of the BGE pair"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    queries = read_rows(args.queries or cfg["queries"])
    chunks = read_rows(cfg["chunks"])
    models = dict.fromkeys(("en", "zh"), args.model) if args.model else None
    retrievers = {
        mode: HybridRetriever(
            chunks, mode=mode, cfg=cfg, models=models, index_dir=cfg["index"]
        )
        for mode in args.modes.split(",")
    }
    if args.pool:
        pool(queries, retrievers, path=cfg["pool"])
        return
    results = {mode: evaluate(queries, r) for mode, r in retrievers.items()}
    path = Path(cfg["metrics"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    keys = list(next(iter(results.values()))["all"])
    print(" | ".join(["Mode", "Type", *keys]))
    print(" | ".join(["---"] * (2 + len(keys))))
    for mode, groups in results.items():
        for group, row in groups.items():
            print(
                " | ".join(
                    [
                        mode,
                        group,
                        *[
                            "—"
                            if v is None
                            else f"{v:.4f}"
                            if isinstance(v, float)
                            else str(v)
                            for v in row.values()
                        ],
                    ]
                )
            )


if __name__ == "__main__":
    main()
