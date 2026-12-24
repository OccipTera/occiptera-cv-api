"""In-memory and on-disk stand-ins for storage, used only by tests.

They live under ``tests`` so no production module can import them.
"""

from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.tests.fakes.tables import build_fake_container

__all__ = ["FakeBlobClient", "build_fake_container"]
