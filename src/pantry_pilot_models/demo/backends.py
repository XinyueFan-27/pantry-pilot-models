"""Inference backends for the local PantryPilot demo gateway (D-023)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

Message = dict[str, Any]
GenerateResult = tuple[str, str, int]


@runtime_checkable
class Backend(Protocol):
    """Protocol implemented by generation backends."""

    last_latency_ms: float
    latencies_ms: list[float]

    def generate(
        self,
        messages: list[Message],
        max_tokens: int,
        seed: int | None = None,
        prefill: str = "",
    ) -> GenerateResult:
        """Return (text, finish_reason, n_tokens) for a chat message list."""
        ...


class MlxBackend:
    """Greedy Apple Silicon inference backend backed by lazily imported `mlx_lm`."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        lazy: bool = False,
        temperature: float = 0.0,
    ) -> None:
        self.model_path = str(model_path)
        self.temperature = temperature
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()
        self.last_latency_ms: float = 0.0
        self.latencies_ms: list[float] = []
        if not lazy:
            self.load()

    def load(self) -> None:
        """Load the MLX model and tokenizer once."""
        if self._model is not None and self._tokenizer is not None:
            return
        import mlx_lm

        self._model, self._tokenizer = mlx_lm.load(self.model_path)

    def _format_prompt(self, messages: list[Message]) -> str:
        tokenizer = self._tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def generate(
        self,
        messages: list[Message],
        max_tokens: int,
        seed: int | None = None,
        prefill: str = "",
    ) -> GenerateResult:
        """Run greedy chat generation and record per-call latency in milliseconds."""
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            self.load()
            t0 = time.perf_counter()
            if seed is not None:
                mx.random.seed(seed)
            prompt = self._format_prompt(messages) + prefill
            sampler = make_sampler(temp=self.temperature)
            chunks: list[str] = []
            finish_reason = "stop"
            n_tokens = 0
            for response in mlx_lm.stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
            ):
                if response.text:
                    chunks.append(response.text)
                if response.finish_reason is not None:
                    finish_reason = response.finish_reason
                n_tokens = int(response.generation_tokens)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = elapsed_ms
            self.latencies_ms.append(elapsed_ms)
            return prefill + "".join(chunks), finish_reason, n_tokens


class FakeBackend:
    """Deterministic in-memory backend for unit tests."""

    def __init__(
        self,
        responses: Sequence[str | GenerateResult]
        | Callable[[list[Message], int, int | None], str | GenerateResult],
    ) -> None:
        self._callable: (
            Callable[[list[Message], int, int | None], str | GenerateResult] | None
        ) = responses if callable(responses) else None
        self._responses: list[str | GenerateResult] = (
            [] if callable(responses) else list(responses)
        )
        self._cursor = 0
        self.calls: list[dict[str, Any]] = []
        self.last_latency_ms: float = 0.0
        self.latencies_ms: list[float] = []

    def generate(
        self,
        messages: list[Message],
        max_tokens: int,
        seed: int | None = None,
        prefill: str = "",
    ) -> GenerateResult:
        """Return the next queued response and record call inputs and latency."""
        t0 = time.perf_counter()
        if self._callable is not None:
            raw = self._callable(messages, max_tokens, seed)
        else:
            if self._cursor >= len(self._responses):
                raise RuntimeError("FakeBackend has no more queued responses.")
            raw = self._responses[self._cursor]
            self._cursor += 1

        if isinstance(raw, str):
            text = raw
            finish_reason = "stop"
            n_tokens = len(text.split()) if text.strip() else 0
        else:
            text, finish_reason, n_tokens = raw

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = elapsed_ms
        self.latencies_ms.append(elapsed_ms)
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "max_tokens": max_tokens,
                "seed": seed,
                "prefill": prefill,
                "latency_ms": elapsed_ms,
            }
        )
        return prefill + text, finish_reason, int(n_tokens)
