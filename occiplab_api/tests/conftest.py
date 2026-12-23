"""Pytest path setup + shared fixtures for the occiplab_api test suite.

Puts the backend root on ``sys.path`` so ``occiplab_api`` is importable.

The ``fake_container`` fixture wires the FastAPI app to in-memory fake
repositories (no Azurite required) so the full service + route stack can be
exercised in unit tests. It overrides the app's lifespan-built container by
patching ``build_container`` before the ``TestClient`` context enters.
"""

import os
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

_AZURITE_CONNECTION_STRING = (
    "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://azurite:10000/devstoreaccount1;"
    "TableEndpoint=http://azurite:10002/devstoreaccount1;"
)
# Tests never read the service's appsettings.json or a settings store: the loaded marker makes core treat the process as already done.
os.environ["CVF_SETTINGS_LOADED"] = "1"
os.environ.setdefault("AZURE_STORAGE_CONNECTION_STRING", _AZURITE_CONNECTION_STRING)
os.environ.setdefault("AZURE_BLOB_CONNECTION_STRING", _AZURITE_CONNECTION_STRING)
# The whole suite is one user making thousands of writes inside a minute: the rate limit
# would refuse the later tests with 429. The limiter itself is covered by its own tests.
os.environ.setdefault("RATE_LIMIT_WRITE_PER_MINUTE", "1000000")
os.environ.setdefault("RATE_LIMIT_READ_PER_MINUTE", "1000000")


def _record_download_headers(fake_blob, monkeypatch):
    """Make the fake's download links take (and remember) the attachment headers the real client signs.

    ``fake_blob.signed`` lists ``(key, content_disposition, content_type)`` of every download link made. Core's own
    fake ignores the two headers until it learns them; this is then a no-op wrapper.
    """
    import inspect

    from cvf_core.testing.blob import FakeBlobClient

    signed: list[tuple[str, str | None, str | None]] = []
    fake_blob.signed = signed
    original = FakeBlobClient.generate_download_sas
    takes_headers = "content_disposition" in inspect.signature(original).parameters

    def generate_download_sas(self, container, key, expiry_seconds=None, *, internal=False,
                              content_disposition=None, content_type=None):
        signed.append((key, content_disposition, content_type))
        if takes_headers:
            return original(self, container, key, expiry_seconds, internal=internal,
                            content_disposition=content_disposition, content_type=content_type)
        return original(self, container, key, expiry_seconds, internal=internal)

    monkeypatch.setattr(FakeBlobClient, "generate_download_sas", generate_download_sas)


@pytest.fixture()
def fake_container(tmp_path, monkeypatch):
    """Build the app against in-memory fake repositories.

    Sets ``UPLOAD_DIR`` to the temp tree and patches
    ``occiplab_api.config.container.build_container`` so the app's lifespan wires
    fakes instead of a live table service. Yields the fake container.
    """
    upload_root = tmp_path / "uploads"
    (upload_root / "tracking").mkdir(parents=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_root))

    from cvf_core.blob.staging import StagingArea
    from cvf_core.testing.blob import FakeBlobClient
    from occiplab_api.config import load_settings
    from occiplab_api.tests.fakes.tables import build_fake_container

    settings = load_settings()
    # Blob-backed video flow: a FakeBlobClient over a temp dir (no Azurite).
    fake_blob = FakeBlobClient(tmp_path / "blob")
    _record_download_headers(fake_blob, monkeypatch)
    fake_blob.ensure_containers(
        (
            settings.blob.video_container,
            settings.blob.dataset_container,
            settings.blob.training_container,
        )
    )
    staging = StagingArea(fake_blob, settings)
    container = build_fake_container(settings, blob_client=fake_blob, staging=staging)

    # Work is always dispatched through the durable queue; tests use an in-memory one.
    from occiplab_api.dispatch.service import RunService
    from occiplab_api.tests.inline_worker import KindFilterQueue

    fake_blob.ensure_containers(["job-requests"])
    container.job_queue = KindFilterQueue()
    container.services["runs"] = RunService(
        container.run_repo, container.job_queue, fake_blob, "job-requests"
    )
    container.services["tracking"].register_run_listener()
    container.services["training"].register_run_listener()
    container.services["quality"].register_run_listener()
    container.services["health"].register_run_observer()

    import occiplab_api.config.container as container_module
    import occiplab_api.main as main_module

    monkeypatch.setattr(container_module, "build_container", lambda s: container)
    monkeypatch.setattr(main_module, "build_container", lambda s: container)

    from occiplab_api.tests.inline_worker import InlineWorker

    worker = InlineWorker(container, fake_blob, monkeypatch)
    worker.start()
    try:
        yield container
    finally:
        worker.stop()


@pytest.fixture(autouse=True)
def _no_release_data(monkeypatch):
    """The shipped bundles.yaml names the bundle that is really published; no test depends on it.

    A test that needs release data points ``workloads.BUNDLES_PATH`` at its own file (and clears the cache) after this runs.
    """
    from occiplab_api.compute import workloads

    monkeypatch.setattr(workloads, "BUNDLES_PATH", workloads.BUNDLES_PATH.with_name("no-release-data.yaml"))
    workloads._release_data.cache_clear()
    yield
    workloads._release_data.cache_clear()
