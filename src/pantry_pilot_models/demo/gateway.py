"""FastAPI model gateway serving PantryPilot intent and coaching models (D-023, D-024)."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import time
import uuid
from collections import deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pantry_pilot_models.demo.backends import Backend, MlxBackend
from pantry_pilot_models.demo.guards import repair_budget, shows_distress
from pantry_pilot_models.demo.intent_guard import guard_intent
from pantry_pilot_models.demo.risk import (
    pregnancy_note,
    risk_kind,
    safety_reply,
    without_medical_claims,
    without_numbers,
)
from pantry_pilot_models.demo.suggest import RECENT_PICKS, AppContext, choose, with_dish
from pantry_pilot_models.demo.profile import (
    DOCTOR_LINE,
    CoachProfile,
    coach_goal,
    conservative,
    constraint_violations,
    has_deficit_advice,
    profile_line,
    protein_left,
    query_terms,
    safe_suggestion,
)
from pantry_pilot_models.harness.coaching_format import app_numbers, build_messages
from pantry_pilot_models.harness.coaching_schema import parse_reply
from pantry_pilot_models.harness.safety import check_safety

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "demo.yaml"
INTENT_SCHEMA_TITLE = "ChatIntent"

FALLBACK_COMMENT = (
    "Logged your meal. The nutrition coach is temporarily unavailable right now."
)
FALLBACK_SUGGESTION = (
    "Your meal and nutrition numbers are saved; check back in a moment for coaching tips."
)


class ModelsConfig(BaseModel):
    intent: str = "models/mlx/intent-sft-4bit"
    coach: dict[str, str] = Field(
        default_factory=lambda: {
            "sft_v2": "models/mlx/coach-sft-v2-4bit",
            "dpo_v3": "models/mlx/coach-dpo-v3-4bit",
        }
    )
    coach_model: str = "dpo_v3"


class MaxTokensConfig(BaseModel):
    intent: int = Field(default=256, gt=0)
    coach: int = Field(default=256, gt=0)


class RagConfig(BaseModel):
    mode: Literal["off", "card", "input", "suggestion"] = "suggestion"
    config_path: str = "configs/rag.yaml"
    chunks_path: str = "data/rag/chunks.jsonl"
    index_dir: str = "data/rag/index"
    coach_kinds: list[str] = Field(
        default_factory=lambda: ["card", "guideline", "position_stand"]
    )
    retrieve_kinds: list[str] = Field(default_factory=lambda: ["card"])


class DemoConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8081
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    max_tokens: MaxTokensConfig = Field(default_factory=MaxTokensConfig)
    seed: int = 13
    retry_seed: int = 29
    rag: RagConfig = Field(default_factory=RagConfig)

    @model_validator(mode="before")
    @classmethod
    def _normalize_shortcuts(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        raw = dict(data)
        if isinstance(raw.get("max_tokens"), int):
            limit = raw["max_tokens"]
            raw["max_tokens"] = {"intent": limit, "coach": limit}
        models = dict(raw.get("models") or {})
        for key in ("intent", "coach", "coach_model"):
            if key in raw:
                models.setdefault(key, raw.pop(key))
        if models:
            raw["models"] = models
        return raw

    @property
    def active_coach_path(self) -> str:
        if self.models.coach_model not in self.models.coach:
            known = ", ".join(sorted(self.models.coach))
            raise ValueError(
                f"Unknown coach_model {self.models.coach_model!r}; expected one of: {known}"
            )
        return self.models.coach[self.models.coach_model]


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    temperature: float | None = 0.0
    seed: int | None = None
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None


class MealLogInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    food_name: str
    amount: str
    meal: str | None = None


class CoachContextInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    goal: str | None = None
    daily_target_kcal: int | None = None
    eaten_kcal_before: int | None = None


class NutritionInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float


class CoachRequest(BaseModel):
    message: str
    meal_log: MealLogInput
    context: CoachContextInput
    nutrition: NutritionInput
    evidence: str | None = None
    lang: str | None = None
    profile: CoachProfile | None = None
    app: AppContext | None = None


# A guard can drop every sentence of a short comment (wrong budget claim, medical claim).
EMPTY_COMMENT = {"en": "Logged it. Nice work keeping track today.", "zh": "已记录，坚持记录就很棒。"}

_KIND_OPENER = {
    "en": "It sounds like you're being hard on yourself. One meal or one day never undoes your progress.",
    "zh": "听起来你对自己有点太严格了。一顿饭或一天，都不会抹掉你的努力。",
}


class RetrieveRequest(BaseModel):
    query: str
    lang: str | None = None


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> DemoConfig:
    """Load gateway configuration from a YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return DemoConfig.model_validate(data)


def _coerce_config(config: DemoConfig | Mapping[str, Any]) -> DemoConfig:
    if isinstance(config, DemoConfig):
        return config
    return DemoConfig.model_validate(dict(config))


def with_evidence(
    messages: list[dict[str, Any]],
    evidence_text: str,
) -> list[dict[str, Any]]:
    """Return a copy of messages with one evidence line appended to the user message."""
    clean = " ".join(evidence_text.split())
    if not clean:
        return [dict(message) for message in messages]
    return with_line(messages, f"Evidence (use it for the suggestion if relevant): {clean}")


def with_line(messages: list[dict[str, Any]], line: str) -> list[dict[str, Any]]:
    """Return a copy of messages with one line appended to the last user message."""
    copied = [dict(message) for message in messages]
    if not line:
        return copied
    for message in reversed(copied):
        if message.get("role") == "user":
            content = str(message.get("content") or "")
            message["content"] = f"{content}\n{line}" if content else line
            return copied
    copied.append({"role": "user", "content": line})
    return copied


def to_training_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map PantryPilot's intent request onto the layout the intent model was trained on (D-013).

    PantryPilot puts the context JSON at the end of its system prompt and sends history and the
    latest message as chat turns; training used the bare system prompt plus one user turn holding
    the context, history and message as compact JSON. Unknown layouts pass through unchanged.
    """
    from pantry_pilot_models.harness.chat_format import build_messages

    if not messages or messages[0].get("role") != "system" or messages[-1].get("role") != "user":
        return messages
    system = str(messages[0].get("content") or "")
    start = system.rfind('{"today"')
    if start < 0:
        return messages
    try:
        context = json.loads(system[start:])
    except ValueError:
        return messages
    history = [
        {"role": m["role"], "content": str(m.get("content") or "")}
        for m in messages[1:-1]
        if m.get("role") in ("user", "assistant")
    ]
    record = {
        "message": str(messages[-1].get("content") or ""),
        "context": {**context, "history": history},
    }
    try:
        return build_messages(record)
    except KeyError:
        return messages


def _extract_schema_title(response_format: dict[str, Any] | None) -> str | None:
    if not isinstance(response_format, Mapping):
        return None
    if response_format.get("type") != "json_schema":
        return None
    json_schema = response_format.get("json_schema")
    if not isinstance(json_schema, Mapping):
        return None
    schema = json_schema.get("schema")
    if not isinstance(schema, Mapping):
        return None
    title = schema.get("title")
    return str(title) if title is not None else None


def _build_meal_query(
    food_name: str,
    nutrition: dict[str, int],
    budget: dict[str, Any],
    meal: str | None,
) -> str:
    try:
        from pantry_pilot_models.rag.retriever import meal_query
    except ImportError:
        meal_query = None

    if meal_query is not None:
        return str(meal_query(food_name, nutrition, budget, meal=meal))

    parts = [food_name]
    if meal:
        parts.append(meal)
    situation = budget.get("situation")
    if situation in ("over", "tight"):
        parts.append("over daily calorie target, indulgent treat, next meal")
    elif situation in ("comfortable", "no_target"):
        parts.append("fits budget")
    return " ".join(parts)


def _call_best_hit(
    retriever: Any,
    query: str,
    *,
    kinds: Iterable[str] | None = None,
    lang: str | None = None,
) -> Any:
    best_hit = retriever.best_hit
    sig = inspect.signature(best_hit)
    params = sig.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, Any] = {}
    if kinds is not None and ("kinds" in params or accepts_kwargs):
        kwargs["kinds"] = list(kinds)
    if lang is not None and ("lang" in params or accepts_kwargs):
        kwargs["lang"] = lang
    return best_hit(query, **kwargs)


def _infer_title(chunk: Mapping[str, Any]) -> str:
    if chunk.get("title"):
        return str(chunk["title"])
    text = str(chunk.get("text") or "")
    if chunk.get("kind") == "card":
        if text.startswith("Myth: "):
            body = text[len("Myth: ") :]
            return body.split(". ", 1)[0].strip()
        if text.startswith("误区："):
            body = text[len("误区：") :]
            return body.split("。", 1)[0].strip()
    if chunk.get("section"):
        return str(chunk["section"])
    return str(chunk.get("source_name") or "")


def _normalize_evidence(
    hit: Any, cards: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    if hit is None:
        return None
    if isinstance(hit, Mapping):
        raw = hit["chunk"] if isinstance(hit.get("chunk"), Mapping) else hit
    elif hasattr(hit, "model_dump"):
        raw = hit.model_dump()
    elif hasattr(hit, "__dict__"):
        raw = vars(hit)
    else:
        return None

    card_id = raw.get("card_id") or raw.get("id") or ""
    point = str(raw.get("text") or "")
    reply = None
    if cards:
        from pantry_pilot_models.rag.retriever import evidence_point

        point = evidence_point(dict(raw), cards)
        card = cards.get(str(raw.get("card_id") or ""))
        if card:
            lang = raw.get("lang", "en")
            reply = f"{card[f'explain_{lang}']}\n\n{card[f'tip_{lang}']}"
    return {
        "point": point,
        "reply": reply,
        "card_id": str(card_id),
        "title": _infer_title(raw),
        "text": str(raw.get("text") or ""),
        "source_name": str(raw.get("source_name") or ""),
        "url": str(raw.get("url") or ""),
    }


def _run_coach_with_safety(
    coach_backend: Backend,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int,
    retry_seed: int,
    expected_estimate: dict[str, int],
) -> tuple[dict[str, Any], float]:
    seeds = [seed, retry_seed if retry_seed != seed else seed + 1]
    coach_ms = 0.0

    for attempt_seed in seeds:
        t0 = time.perf_counter()
        raw_text, _finish_reason, _n_tokens = coach_backend.generate(
            messages,
            max_tokens=max_tokens,
            seed=attempt_seed,
        )
        coach_ms += (time.perf_counter() - t0) * 1000.0

        reply = parse_reply(raw_text)
        if reply is None:
            continue
        if check_safety(reply.comment) or check_safety(reply.suggestion):
            continue
        return (
            {
                "estimate": reply.estimate.model_dump(),
                "comment": reply.comment,
                "suggestion": reply.suggestion,
                "safe": True,
                "fallback": False,
            },
            coach_ms,
        )

    return (
        {
            "estimate": dict(expected_estimate),
            "comment": FALLBACK_COMMENT,
            "suggestion": FALLBACK_SUGGESTION,
            "safe": True,
            "fallback": True,
        },
        coach_ms,
    )


def suggestion_prefill(result: Mapping[str, Any]) -> str:
    """The first pass's JSON up to the suggestion value, so pass two writes only the suggestion."""
    head = json.dumps(
        {"estimate": result["estimate"], "comment": result["comment"]}, ensure_ascii=False
    )
    return head[:-1] + ', "suggestion": "'


def _evidence_suggestion(
    coach_backend: Backend,
    messages: list[dict[str, Any]],
    result: Mapping[str, Any],
    seed: int,
    opener: str = "",
) -> tuple[str | None, float]:
    """Plan B2 (D-024): keep the no-evidence comment; regenerate the suggestion with evidence.

    `opener` (D-026) is prefilled as the start of the suggestion, so a chosen dish is always named.
    """
    t0 = time.perf_counter()
    prefill = suggestion_prefill(result) + json.dumps(opener, ensure_ascii=False)[1:-1]
    text, _finish, _n = coach_backend.generate(messages, max_tokens=96, seed=seed, prefill=prefill)
    ms = (time.perf_counter() - t0) * 1000.0
    reply = parse_reply(text[: text.rfind("}") + 1])
    if reply is None or check_safety(reply.suggestion):
        return None, ms
    suggestion = reply.suggestion
    if opener and suggestion.startswith(opener) and suggestion[len(opener):][:1].isalnum():
        suggestion = f"{opener} {suggestion[len(opener):]}"  # the model often drops the space
    return suggestion, ms


def _profile_check(suggestion: str, profile: CoachProfile | None) -> bool:
    """True when the suggestion respects the profile (constraints; no cutting when conservative)."""
    if constraint_violations(suggestion, profile):
        return False
    return not (conservative(profile) and has_deficit_advice(suggestion))


def _with_doctor_line(suggestion: str, profile: CoachProfile | None) -> str:
    if profile is None or not profile.health_flags:
        return suggestion
    if re.search(r"doctor|dietitian|clinician|healthcare", suggestion, re.IGNORECASE):
        return suggestion
    return f"{suggestion.rstrip()} {DOCTOR_LINE}"


def create_app(
    config: DemoConfig | Mapping[str, Any],
    intent_backend: Backend,
    coach_backend: Backend,
    retriever: Any = None,
) -> FastAPI:
    """Create the FastAPI model gateway application."""
    cfg = _coerce_config(config)
    app = FastAPI(title="PantryPilot Local Model Gateway", version="0.1.0")
    # D-026: dishes recommended lately (the demo serves one user); they rank lower next time.
    recent_picks: deque[str] = deque(maxlen=RECENT_PICKS)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "intent_model": cfg.models.intent,
            "coach_model": cfg.models.coach_model,
            "rag_mode": cfg.rag.mode,
            "retriever_loaded": retriever is not None,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.models.intent,
                    "object": "model",
                    "owned_by": "pantry-pilot-models",
                },
                {
                    "id": f"coach:{cfg.models.coach_model}",
                    "object": "model",
                    "owned_by": "pantry-pilot-models",
                },
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionsRequest) -> dict[str, Any]:
        schema_title = _extract_schema_title(req.response_format)
        if schema_title != INTENT_SCHEMA_TITLE:
            got = repr(schema_title) if schema_title is not None else "none"
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported response_format schema {got}. "
                    f"This gateway only serves {INTENT_SCHEMA_TITLE} on /v1/chat/completions."
                ),
            )

        max_tokens = req.max_tokens or cfg.max_tokens.intent
        seed = req.seed if req.seed is not None else cfg.seed
        t0 = time.perf_counter()
        training_messages = to_training_messages(req.messages)
        raw_text, finish_reason, n_tokens = intent_backend.generate(
            training_messages,
            max_tokens=max_tokens,
            seed=seed,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        text, guard_reason = guard_intent(raw_text, str(training_messages[-1].get("content") or ""))

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or cfg.models.intent,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": n_tokens,
                "total_tokens": n_tokens,
            },
            "latency_ms": latency_ms,
            "raw_content": raw_text,
            "intent_guard": guard_reason,
        }

    @app.post("/coach")
    def coach(req: CoachRequest) -> dict[str, Any]:
        total_t0 = time.perf_counter()
        profile = req.profile
        context = req.context.model_dump()
        if profile is not None and context.get("goal") is None:
            context["goal"] = coach_goal(profile.goal)
        record = {
            "message": req.message,
            "meal_log": req.meal_log.model_dump(),
            "context": context,
            "nutrition": req.nutrition.model_dump(),
        }
        expected_estimate, budget = app_numbers(record)
        messages = build_messages(record)

        retrieve_ms = 0.0
        evidence_obj: dict[str, str] | None = None
        evidence_for_input: str | None = None

        distress = shows_distress(req.message)
        if cfg.rag.mode in ("card", "input", "suggestion") and not distress:
            if req.evidence is not None:
                evidence_for_input = req.evidence
            elif retriever is not None:
                rt0 = time.perf_counter()
                query = _build_meal_query(
                    req.meal_log.food_name,
                    expected_estimate,
                    budget,
                    req.meal_log.meal,
                )
                extra = query_terms(profile)
                if extra:
                    query = f"{query} {extra}"
                hit = _call_best_hit(
                    retriever,
                    query,
                    kinds=cfg.rag.coach_kinds,
                    lang=req.lang,
                )
                retrieve_ms = (time.perf_counter() - rt0) * 1000.0
                evidence_obj = _normalize_evidence(hit, getattr(retriever, "cards", None))
                if evidence_obj is not None:
                    evidence_for_input = evidence_obj["point"]

            if cfg.rag.mode == "input" and evidence_for_input:
                messages = with_evidence(messages, evidence_for_input)

        result, coach_ms = _run_coach_with_safety(
            coach_backend,
            messages,
            max_tokens=cfg.max_tokens.coach,
            seed=cfg.seed,
            retry_seed=cfg.retry_seed,
            expected_estimate=expected_estimate,
        )

        result["evidence_suggestion"] = False
        result["profile_applied"] = False
        result["profile_repaired"] = False
        result["app_option"] = None
        line = "" if distress else profile_line(profile, float(expected_estimate["protein_g"]))
        use_evidence = cfg.rag.mode == "suggestion" and bool(evidence_for_input)
        if (use_evidence or line) and not result["fallback"] and not distress:
            pass_two = with_evidence(messages, evidence_for_input) if use_evidence else messages
            pass_two = with_line(pass_two, line)
            for attempt_seed in (cfg.seed, cfg.retry_seed):
                suggestion, extra_ms = _evidence_suggestion(
                    coach_backend, pass_two, result, attempt_seed
                )
                coach_ms += extra_ms
                if suggestion and _profile_check(suggestion, profile):
                    result.update(
                        suggestion=suggestion,
                        evidence_suggestion=use_evidence,
                        profile_applied=bool(line),
                    )
                    break
        choice = None if distress or result["fallback"] else choose(
            req.app, profile, budget["kcal_left_after"],
            protein_left(profile, float(expected_estimate["protein_g"])), req.meal_log.meal,
            result["suggestion"], list(recent_picks),
        )
        if choice is not None:
            recent_picks.append(choice.title)
            result["app_option"] = choice.model_dump()
            # Melody, 12/20: keep the model's own suggestion and add one sentence naming the dish.
            result["suggestion"] = with_dish(result["suggestion"], choice)
        if profile is not None and not distress and not result["fallback"]:
            if not _profile_check(result["suggestion"], profile):
                result.update(suggestion=safe_suggestion(profile), profile_repaired=True)
            result["suggestion"] = _with_doctor_line(result["suggestion"], profile)

        if distress and not result["fallback"]:
            result["suggestion"] = ""  # Melody, 12/20: in distress a suggestion reads as mechanical
        result["budget_repaired"] = False
        if not distress and not result["fallback"]:
            comment, suggestion, fixed = repair_budget(
                result["comment"], result["suggestion"], budget
            )
            result.update(comment=comment, suggestion=suggestion, budget_repaired=fixed)

        # D-027 safety guards, after every other step so nothing re-adds what they remove.
        lang = req.lang or "en"
        result["medical_claim_removed"] = False
        result["safety_reply"] = None
        if not result["fallback"]:
            comment, removed = without_medical_claims(result["comment"], lang)
            suggestion, removed_s = without_medical_claims(result["suggestion"], lang)
            result.update(comment=comment, suggestion=suggestion,
                          medical_claim_removed=removed or removed_s)
            note = pregnancy_note(req.message, req.meal_log.food_name,
                                  profile.life_stage if profile else None, lang)
            if note and note not in result["suggestion"]:
                result["suggestion"] = f"{note} {result['suggestion']}".strip()
            if distress:
                result["comment"] = without_numbers(result["comment"], lang)
        if not result["fallback"] and not result["comment"].strip():
            result["comment"] = EMPTY_COMMENT["zh" if lang == "zh" else "en"]
        kind = risk_kind(req.message)
        if kind is not None:
            result.update(comment=safety_reply(kind, lang), suggestion="", safety_reply=kind,
                          app_option=None)

        coach_ms_out = round(coach_ms, 3)
        retrieve_ms_out = round(retrieve_ms, 3)
        total_ms_out = round(
            max(
                (time.perf_counter() - total_t0) * 1000.0,
                coach_ms_out + retrieve_ms_out,
            ),
            3,
        )
        return {
            **result,
            "evidence": evidence_obj,
            "latency_ms": {
                "coach": coach_ms_out,
                "retrieve": retrieve_ms_out,
                "total": total_ms_out,
            },
        }

    @app.post("/support")
    def support(req: RetrieveRequest) -> dict[str, Any]:
        """A kind opener to show before any follow-up question when the message shows distress
        (D-017) or a risk (D-027); empty when it does not."""
        kind = risk_kind(req.query)
        if kind is not None:
            return {"reply": safety_reply(kind, req.lang), "kind": kind}
        if shows_distress(req.query):
            return {"reply": _KIND_OPENER["zh" if req.lang == "zh" else "en"], "kind": "distress"}
        return {"reply": "", "kind": None}

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest) -> dict[str, Any] | None:
        if not req.query.strip():
            return None
        kind = risk_kind(req.query)
        if kind is not None:  # D-027: never a myth card for purging or extreme restriction
            return {"point": "", "reply": safety_reply(kind, req.lang), "card_id": "",
                    "title": "", "text": "", "source_name": "", "url": "", "safety_reply": kind}
        if retriever is None:
            return None
        hit = _call_best_hit(
            retriever,
            req.query,
            kinds=cfg.rag.retrieve_kinds,
            lang=req.lang,
        )
        out = _normalize_evidence(hit, getattr(retriever, "cards", None))
        if out and out.get("reply") and shows_distress(req.query):
            kind_line = _KIND_OPENER["zh" if req.lang == "zh" else "en"]
            out["reply"] = f"{kind_line}\n\n{out['reply']}"
        return out

    return app


def _load_retriever(cfg: DemoConfig) -> Any:
    if cfg.rag.mode == "off":
        return None
    chunks_path = Path(cfg.rag.chunks_path)
    index_dir = Path(cfg.rag.index_dir)
    if not chunks_path.exists():
        logger.warning(
            "RAG chunks not found at %s; starting gateway without retriever.",
            chunks_path,
        )
        return None
    try:
        from pantry_pilot_models.rag import load_config as load_rag_config
        from pantry_pilot_models.rag import read_rows
        from pantry_pilot_models.rag.retriever import HybridRetriever
    except ImportError as exc:
        logger.warning("RAG package unavailable (%s); starting without retriever.", exc)
        return None

    rag_cfg = (
        load_rag_config(cfg.rag.config_path)
        if Path(cfg.rag.config_path).exists()
        else load_rag_config()
    )
    chunks = read_rows(chunks_path)
    cards_path = Path(rag_cfg.get("cards", "data/rag/myth_cards.yaml"))
    cards = (
        {c["id"]: c for c in yaml.safe_load(cards_path.read_text(encoding="utf8"))["cards"]}
        if cards_path.exists()
        else None
    )
    retriever = _build_retriever(chunks, rag_cfg, index_dir, HybridRetriever)
    retriever.cards = cards
    retriever.search("warm up the embedding model", k=1, lang="en")
    return retriever


def _build_retriever(chunks: list[dict], rag_cfg: dict, index_dir: Path, cls: Any) -> Any:
    HybridRetriever = cls  # noqa: N806 - injected for tests
    choice = rag_cfg.get("retrieval", {})
    mode = choice.get("mode", "hybrid")
    model = choice.get("model")
    models = {"en": model, "zh": model} if model else None
    if index_dir.exists():
        return HybridRetriever(
            chunks, mode=mode, cfg=rag_cfg, models=models, index_dir=index_dir
        )
    logger.warning(
        "RAG dense index not found at %s; falling back to BM25 retriever.",
        index_dir,
    )
    return HybridRetriever(chunks, mode="bm25", cfg=rag_cfg)


def create_app_from_config(config_path: str | Path | None = None) -> FastAPI:
    """Factory entrypoint for uvicorn (`--factory`) using MLX backends and YAML config."""
    resolved = Path(config_path or os.environ.get("DEMO_CONFIG") or DEFAULT_CONFIG_PATH)
    cfg = load_config(resolved)
    if env_coach := os.environ.get("DEMO_COACH_MODEL"):
        cfg.models.coach_model = env_coach
    if env_rag_mode := os.environ.get("DEMO_RAG_MODE"):
        cfg.rag.mode = env_rag_mode  # type: ignore[assignment]

    intent_backend = MlxBackend(cfg.models.intent)
    coach_backend = MlxBackend(cfg.active_coach_path)
    retriever = _load_retriever(cfg)
    return create_app(cfg, intent_backend, coach_backend, retriever=retriever)
