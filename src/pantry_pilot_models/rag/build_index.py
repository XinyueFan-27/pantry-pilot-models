"""Rebuild chunks and dense caches. BM25 is cheap to construct in memory."""

import argparse
from pathlib import Path

from . import CONFIG, load_config
from .corpus import build_corpus
from .retriever import DenseIndex, language_chunks, sentence_transformer_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--models", help="Comma-separated model keys (default: all)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    models = args.models.split(",") if args.models else list(cfg["models"])
    if unknown := set(models) - cfg["models"].keys():
        parser.error(f"Unknown models: {unknown}")
    chunks = build_corpus(cfg)
    for key in models:
        model = cfg["models"][key]
        embed = sentence_transformer_embedder(model["name"])
        for lang, prefix in model["prefixes"].items():
            docs = language_chunks(chunks, lang)
            DenseIndex(docs, embed, prefix).save(Path(cfg["index"]) / key / lang)
            print(key, lang, len(docs))


if __name__ == "__main__":
    main()
