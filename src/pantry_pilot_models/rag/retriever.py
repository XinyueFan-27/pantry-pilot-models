"""Language-routed BM25 and cosine retrieval with reciprocal rank fusion."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from . import load_config
from .normalize import detect_lang, normalize_en, normalize_zh, synonym_map

type Embedder = Callable[[list[str]], np.ndarray]
_DEFAULT = load_config()


class BM25Index:
    def __init__(
        self,
        chunks: list[dict],
        lang: str = "en",
        k1: float = 1.5,
        b: float = 0.75,
        synonyms: dict | None = None,
    ):
        mapping = synonym_map(_DEFAULT["synonyms"] if synonyms is None else synonyms)
        self.normalize = (
            normalize_zh if lang == "zh" else lambda text: normalize_en(text, mapping)
        )
        self.docs = [Counter(self.normalize(c["index_text"])) for c in chunks]
        n = len(chunks)
        df = Counter(term for doc in self.docs for term in doc)
        self.idf = {t: math.log1p((n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        avg = sum(d.total() for d in self.docs) / max(1, n) or 1
        self.norm = [k1 * (1 - b + b * d.total() / avg) for d in self.docs]
        self.k1 = k1

    def scores(self, query: str) -> np.ndarray:
        terms = sorted(set(self.normalize(query)) & self.idf.keys())
        return np.array(
            [
                sum(
                    self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + norm)
                    for t in terms
                    if d[t]
                )
                for d, norm in zip(self.docs, self.norm)
            ],
            dtype=float,
        )


def sentence_transformer_embedder(model_name: str) -> Embedder:
    model = None

    def embed(texts: list[str]) -> np.ndarray:
        nonlocal model
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    return embed


def _unit(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(
        self,
        chunks: list[dict],
        embed_fn: Embedder,
        prefix: str = "",
        *,
        vectors: np.ndarray | None = None,
    ):
        self.ids = [c["id"] for c in chunks]
        self.embed = embed_fn
        self.prefix = prefix
        self.vectors = _unit(
            vectors
            if vectors is not None
            else embed_fn([c["index_text"] for c in chunks])
        )
        if len(self.vectors) != len(chunks):
            raise ValueError("Embedding count mismatch")

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ _unit(self.embed([self.prefix + query]))[0]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(
        cls, path: Path, chunks: list[dict], embed_fn: Embedder, prefix: str = ""
    ) -> "DenseIndex":
        if json.loads((path / "ids.json").read_text()) != [c["id"] for c in chunks]:
            raise ValueError("Index IDs differ from corpus. Rebuild the index.")
        return cls(
            chunks,
            embed_fn,
            prefix,
            vectors=np.load(path / "vectors.npy", allow_pickle=False),
        )


def language_chunks(chunks: list[dict], lang: str) -> list[dict]:
    return [
        c for c in chunks if c["lang"] == lang and (lang == "en" or c["kind"] == "card")
    ]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict],
        embed_fn: Embedder | None = None,
        *,
        mode: str = "hybrid",
        cfg: dict = _DEFAULT,
        models: dict | None = None,
        index_dir: str | Path | None = None,
        min_dense_score: float | None = None,
        min_bm25_score: float | None = None,
    ):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(mode)
        self.mode = mode
        thresholds = cfg["thresholds"]
        self.min_dense_score = (
            thresholds["min_dense_score"]
            if min_dense_score is None
            else min_dense_score
        )
        self.min_bm25_score = (
            thresholds["min_bm25_score"] if min_bm25_score is None else min_bm25_score
        )
        self.docs = {}
        self.bm25 = {}
        self.dense = {}
        factories = {}
        for lang in ("en", "zh"):
            docs = language_chunks(chunks, lang)
            if not docs:
                continue
            self.docs[lang] = docs
            self.bm25[lang] = BM25Index(docs, lang, synonyms=cfg["synonyms"])
            if mode == "bm25":
                continue
            key = models[lang] if models else f"bge-small-{lang}"
            model = cfg["models"][key]
            if key not in factories:
                factories[key] = embed_fn or sentence_transformer_embedder(
                    model["name"]
                )
            args = (docs, factories[key], model["prefixes"][lang])
            self.dense[lang] = (
                DenseIndex(*args)
                if index_dir is None
                else DenseIndex.load(Path(index_dir) / key / lang, *args)
            )

    def search(
        self,
        query: str,
        k: int = 3,
        lang: str | None = None,
        kinds: Iterable[str] | None = None,
        topics: Iterable[str] | None = None,
        *,
        min_dense_score: float | None = None,
        min_bm25_score: float | None = None,
    ) -> list[dict]:
        lang = lang or detect_lang(query)
        docs = self.docs.get(lang, [])
        if kinds is not None:
            kinds = set(kinds)
        if topics is not None:
            topics = set(topics)
        candidates = [
            i
            for i, c in enumerate(docs)
            if (kinds is None or c["kind"] in kinds)
            and (topics is None or not topics.isdisjoint(c["topics"]))
        ]
        if not candidates or k <= 0 or not query.strip():
            return []
        bm = self.bm25[lang].scores(query)
        dense = self.dense[lang].scores(query) if lang in self.dense else None
        if min_dense_score is not None or min_bm25_score is not None:
            bm_floor = self.min_bm25_score if min_bm25_score is None else min_bm25_score
            dense_floor = (
                self.min_dense_score if min_dense_score is None else min_dense_score
            )
            if max(bm[candidates]) < bm_floor and (
                dense is None or max(dense[candidates]) < dense_floor
            ):
                return []

        def ranks(scores, indices):
            return {
                i: r for r, i in enumerate(sorted(indices, key=lambda i: -scores[i]), 1)
            }

        br = ranks(bm, [i for i in candidates if bm[i] > 0])
        dr = ranks(dense, candidates) if dense is not None else {}
        hits = []
        for i in candidates:
            if self.mode == "bm25":
                if i not in br:
                    continue
                score = bm[i]
            elif self.mode == "dense":
                score = dense[i]
            else:
                score = sum(1 / (60 + r[i]) for r in (br, dr) if i in r)
            hits.append(
                dict(
                    chunk=docs[i],
                    score=float(score),
                    bm25_rank=br.get(i),
                    dense_rank=dr.get(i),
                    dense_score=float(dense[i]) if dense is not None else None,
                )
            )
        return sorted(hits, key=lambda hit: -hit["score"])[:k]

    def best_hit(
        self,
        query: str,
        lang: str | None = None,
        kinds: Iterable[str] | None = None,
        topics: Iterable[str] | None = None,
        *,
        min_dense_score: float | None = None,
        min_bm25_score: float | None = None,
    ) -> dict | None:
        hits = self.search(
            query,
            1,
            lang,
            kinds,
            topics,
            min_bm25_score=self.min_bm25_score
            if min_bm25_score is None
            else min_bm25_score,
            min_dense_score=self.min_dense_score
            if min_dense_score is None
            else min_dense_score,
        )
        return hits[0] if hits else None


_DRINK = r"\b(tea|latte|soda|juice|coffee|boba|smoothie|frappuccino|lemonade|milkshake|cola|coke|kombucha|pepper|milk|shake)s?$|\b(soda|juice|boba|smoothie|lemonade|milkshake|cola|coke|kombucha)\b"
_ALCOHOL = r"\b(beer|wine|cocktail|margarita|sake|whiskey|vodka|old fashioned|mojito|sangria|ale)s?\b"
_UNSWEETENED = r"\b(unsweetened|zero sugar|sugar[- ]free|diet|black coffee|sparkling water)\b"
_FRIED = r"\b(fried|fries|deep[- ]fried|tempura|nuggets?|chips|crispy|popcorn chicken|wings|churros?|kawali)\b"
_REFINED = r"\b(white bread|white rice|jasmine rice|rice krispies|pasta|noodles?|ramen|ramyeon|crackers?|bagels?|pizza|tortillas?|waffles?|pancakes?|cereal|knots|biryani|congee|dosas?|sourdough|bun|roll|croissant|sub|quesadilla|enchiladas?|spanish rice|fried rice)\b"
_WHOLE = r"\b(whole[- ]wheat|whole[- ]grain|oats?|oatmeal|quinoa|brown rice|granola)\b"
_FRUIT_VEG = r"\b(fruit|mango|grapefruit|berr(y|ies)|apple|banana|orange|grapes|carrots?|cucumber|spinach|broccoli|cauliflower|salad|vegetables?|veggies?|kale|peppers?)\b"
_DESSERT = r"\b(cake|cookie|ice[ -]cream|donut|doughnut|chocolate|candy|pie|brownie|cheesecake|krispies? treat|cupcake|pastry|blizzard|churros?|pudding|cinnamon roll|jelly)s?\b"


def meal_query(
    food_name: str,
    nutrition: dict,
    budget: dict,
    meal: str | None = None,
    *,
    thresholds: dict = _DEFAULT["meal"],
) -> str:
    parts = [food_name]
    if meal:
        parts.append(meal)
    if budget["situation"] in ("over", "tight"):
        parts.append("over daily calorie target, indulgent treat, next meal")
    elif budget["situation"] in ("comfortable", "no_target"):
        parts.append("fits budget")
    kcal = nutrition["kcal"]
    name = food_name.lower()
    drink = bool(re.search(_DRINK, name))
    alcohol = bool(re.search(_ALCOHOL, name))
    unsweetened = bool(re.search(_UNSWEETENED, name))
    if nutrition["protein_g"] < thresholds["protein_g"] and kcal >= thresholds["kcal"]:
        if not (drink or alcohol):
            parts.append("low protein add protein")
    if re.search(_REFINED, name) and not re.search(_WHOLE, name):
        parts.append("refined carbohydrate whole grains")
    if re.search(_FRUIT_VEG, name) and not drink:
        parts.append("vegetables fruits")
    if re.search(_FRIED, name):
        parts.append("deep fried cooking method")
    elif kcal > 0 and 9 * nutrition["fat_g"] >= thresholds["fat_share"] * kcal:
        parts.append("high fat healthy fats")
    if alcohol:
        parts.append("alcohol drink less alcohol")
    elif unsweetened:
        parts.append("zero calorie drink water")
    elif drink and "protein" not in name:
        parts.append("sugar-sweetened beverage added sugar")
    if re.search(_DESSERT, name) and "protein" not in name:
        parts.append("dessert added sugar")
    if re.search(r"\b(granola bars?|flavou?red yogurt|cereal bars?)\b", name):
        parts.append("added sugar food label")
    if "protein" in name and re.search(r"\b(powder|shake|bar)s?\b", name):
        parts.append("protein supplement")
    return " ".join(parts)


def evidence_point(chunk: dict, cards: dict[str, dict] | None = None, max_words: int = 45) -> str:
    """One short evidence line for the coaching input (plan B, D-024).

    Cards give their tip and the first sentence of their explanation (never the myth claim);
    guideline and position-stand chunks give their first sentences, cut to ``max_words``.
    """
    lang = chunk.get("lang", "en")
    card = (cards or {}).get(chunk.get("card_id") or "")
    if card:
        explain = card[f"explain_{lang}"]
        first = re.split(r"(?<=[.!?。！？])\s*", explain.strip())[0]
        return f"{first} {card[f'tip_{lang}']}".strip()
    words: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(chunk["text"].split())):
        if words and len(words) + len(sentence.split()) > max_words:
            break
        words.extend(sentence.split())
    return " ".join(words[:max_words])
