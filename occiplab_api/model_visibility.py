"""Whether a trained model is published: the one rule for every place that lists or opens a model.

A finished run is recorded with ``published: false`` and stays hidden from the Models library, evaluation and
export until its owner publishes it. A run with no ``published`` value (one recorded before this rule) counts
as published, so nothing stored needs migrating.
"""
from __future__ import annotations

from typing import Any, Mapping


def is_published(run: Mapping[str, Any] | None) -> bool:
    """True unless the run was explicitly recorded as unpublished."""
    return run is None or run.get("published") is not False
