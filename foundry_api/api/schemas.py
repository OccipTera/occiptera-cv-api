"""Shared wire-model helpers: camelCase JSON aliases and cursor pagination."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

T = TypeVar("T")


class CamelModel(BaseModel):
    """Python stays snake_case; JSON is camelCase."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class StrictRequest(CamelModel):
    """Request bodies reject unknown fields."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class Page(CamelModel, Generic[T]):
    items: list[T]
    next_cursor: str | None = None
