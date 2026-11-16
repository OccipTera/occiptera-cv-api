"""The model catalog (``catalog.yaml``): which models the product offers.

Lightweight on purpose (PyYAML only) so the API and the GPU workers share one
list. The file is validated once; any mistake raises ``ValueError`` naming the entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CATALOG_PATH = Path(__file__).with_name("catalog.yaml")
_ID = __import__("re").compile(r"^[a-z0-9][a-z0-9_.+-]{0,63}$")


@dataclass(frozen=True)
class TrackingModel:
    id: str
    name: str
    description: str
    checkpoint: str
    config: str
    default: bool = False
    # Where the checkpoint can be fetched from, and its SHA-256. A worker downloads (and verifies) a
    # checkpoint that is not on disk yet; the default one is baked into the image.
    url: str = ""
    sha256: str = ""


@dataclass(frozen=True)
class TrainingModel:
    id: str
    name: str


@dataclass(frozen=True)
class Catalog:
    tracking_models: tuple[TrackingModel, ...]
    training_models: tuple[TrainingModel, ...]

    @property
    def default_tracking_model(self) -> TrackingModel:
        return next(m for m in self.tracking_models if m.default)

    def tracking_model(self, model_id: str | None) -> TrackingModel:
        """The named model, or the default for a missing or unknown id (legacy jobs)."""
        return next((m for m in self.tracking_models if m.id == model_id), self.default_tracking_model)

    @property
    def training_model_ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.training_models)


def _entries(raw: Any, section: str, required: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"catalog.yaml: '{section}' must be a non-empty list")
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"catalog.yaml: {section}[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        for field in required:
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{where} needs a non-empty '{field}'")
        if not _ID.match(entry["id"]):
            raise ValueError(f"{where}: id {entry['id']!r} may use lowercase letters, digits and _ . + - only")
        if entry["id"] in seen:
            raise ValueError(f"{where}: duplicate id {entry['id']!r}")
        seen.add(entry["id"])
    return raw


def _url(entry: dict[str, Any]) -> str:
    url = str(entry.get("url") or "")
    if url and not url.startswith("https://"):
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: 'url' must be an https address")
    return url


def _sha256(entry: dict[str, Any]) -> str:
    digest = str(entry.get("sha256") or "").lower()
    if digest and not __import__("re").fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: 'sha256' must be 64 hex characters")
    if entry.get("url") and not digest:
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: a 'url' needs its 'sha256'")
    return digest


def parse_catalog(text: str) -> Catalog:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("catalog.yaml: expected a mapping with 'version: 1'")
    tracking = tuple(
        TrackingModel(
            id=e["id"], name=e["name"], description=e.get("description", ""),
            checkpoint=e["checkpoint"], config=e["config"], default=bool(e.get("default", False)),
            url=_url(e), sha256=_sha256(e),
        )
        for e in _entries(data.get("tracking_models"), "tracking_models", ("id", "name", "checkpoint", "config"))
    )
    if sum(1 for m in tracking if m.default) != 1:
        raise ValueError("catalog.yaml: exactly one tracking model must have 'default: true'")
    training = tuple(
        TrainingModel(id=e["id"], name=e["name"])
        for e in _entries(data.get("training_models"), "training_models", ("id", "name"))
    )
    return Catalog(tracking_models=tracking, training_models=training)


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    return parse_catalog(CATALOG_PATH.read_text(encoding="utf-8"))
