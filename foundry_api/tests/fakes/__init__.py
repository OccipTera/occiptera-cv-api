"""In-memory and on-disk stand-ins for storage, used only by tests.

They live under ``tests`` so no production module can import them.
"""

from foundry_api.tests.fakes.blob import FakeBlobClient
from foundry_api.tests.fakes.tables import build_fake_container

__all__ = ["FakeBlobClient", "build_fake_container"]
