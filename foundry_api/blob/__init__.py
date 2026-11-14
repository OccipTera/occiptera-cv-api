"""Azure Blob Storage layer (leaf package).

Holds the single :class:`BlobClient` (the only place the Azure Blob SDK is
touched), the key layout (:mod:`foundry_api.blob.keys`), the local
:class:`StagingArea` (blob -> local file for cv2/GPU), and a
:class:`FakeBlobClient` for unit tests.

This is a **leaf** package (like ``cache/``) — it imports only ``config`` and
never ``services`` or ``config.container`` — so it cannot create a circular
import through the DI container.
"""

from __future__ import annotations

from foundry_api.blob.client import BlobClient, BlobStorageError
from foundry_api.blob.fake import FakeBlobClient
from foundry_api.blob.staging import StagingArea
from foundry_api.config import Settings


def build_blob_client(settings: Settings) -> BlobClient:
    """Construct the real blob client from settings."""
    return BlobClient(settings.blob)


__all__ = [
    "BlobClient",
    "BlobStorageError",
    "FakeBlobClient",
    "StagingArea",
    "build_blob_client",
]
