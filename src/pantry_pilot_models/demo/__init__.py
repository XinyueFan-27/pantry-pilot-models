"""Local demo model gateway package (D-023, D-024)."""

from .backends import Backend, FakeBackend, MlxBackend

__all__ = ["Backend", "FakeBackend", "MlxBackend"]
