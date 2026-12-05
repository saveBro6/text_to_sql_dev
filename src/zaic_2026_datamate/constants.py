"""Global constants for the ZAIC 2026 DataMate pipeline.

Maintains zero internal project dependencies to eliminate circular import risks.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_BASE_OUTPUT_DIR: Path = Path("/tmp/zaic_db")

__all__ = ["DEFAULT_BASE_OUTPUT_DIR"]
