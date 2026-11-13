"""SAM 2 model catalog route: the base models the tracking image ships with."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class ModelOption(BaseModel):
    id: str
    name: str
    description: str


@router.get("/models", response_model=List[ModelOption])
async def list_models() -> List[ModelOption]:
    """Return the three SAM2 models that are now supported."""
    return [
        ModelOption(
            id="base_plus",
            name="SAM2.1 Hiera Base+",
            description="Balanced accuracy/speed tracker"
        ),
        ModelOption(
            id="large",
            name="SAM2.1 Hiera Large",
            description="Highest accuracy, slower"
        ),
        ModelOption(
            id="tiny",
            name="SAM2.1 Hiera Tiny",
            description="Fastest, lower accuracy"
        )
    ]
