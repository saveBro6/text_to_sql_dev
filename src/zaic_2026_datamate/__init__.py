"""Top-level package entrypoints for ZAIC 2026 DataMate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def main() -> None:
    print("Hello from zaic-2026-datamate!")


def eval_main(argv: list[str] | None = None) -> int:
    """Delegate zaic-eval CLI execution to scripts/evaluation_submission.py."""
    candidates = (
        Path(__file__).resolve().parents[2] / "scripts" / "evaluation_submission.py",
        Path.cwd() / "scripts" / "evaluation_submission.py",
    )
    script_path = next((path for path in candidates if path.is_file()), None)
    if script_path is None:
        raise FileNotFoundError(
            "Could not locate scripts/evaluation_submission.py for zaic-eval."
        )

    spec = importlib.util.spec_from_file_location("evaluation_submission", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return int(module.main(argv))
