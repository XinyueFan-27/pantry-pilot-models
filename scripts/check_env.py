"""Check local Python, PyTorch, and accelerator availability."""

from __future__ import annotations

import platform


def get_python_version() -> str:
    """Return the current Python version string."""
    return platform.python_version()


def detect_torch_and_device() -> tuple[str | None, str]:
    """Return (torch_version_or_none, available_device)."""
    try:
        import torch
    except ImportError:
        return None, "cpu"

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return torch.__version__, device


def main() -> None:
    """Print Python version, PyTorch version, and available device."""
    python_version = get_python_version()
    torch_version, device = detect_torch_and_device()

    print(f"Python: {python_version}")
    if torch_version is None:
        print("torch not installed")
    else:
        print(f"Torch: {torch_version}")
    print(f"Device: {device}")


if __name__ == "__main__":
    main()
