"""SAM 2 model catalog route: the base models the tracking image ships with."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter
from pydantic import BaseModel

from foundry_api.catalog import load_catalog

router = APIRouter()


class ModelOption(BaseModel):
    id: str
    name: str
    description: str


@router.get("/models", response_model=List[ModelOption])
async def list_models() -> List[ModelOption]:
    """The tracking models in ``catalog.yaml``."""
    return [ModelOption(id=m.id, name=m.name, description=m.description) for m in load_catalog().tracking_models]
