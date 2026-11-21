"""BlobClient: a thin, single-exception wrapper over azure-storage-blob.

This is the **only** place in the API that touches the Azure Blob SDK. Every
method raises :class:`BlobStorageError` (wrapping ``azure.core.exceptions.*``)
so callers never see raw SDK types. The SDK is synchronous; callers invoke
these through ``asyncio.to_thread`` so the event loop is never blocked.

The client is built from a connection string (env-only, see
``BlobSettings``) and owns one ``BlobServiceClient``. Per-container
``ContainerClient`` handles are cached lazily.
"""

from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable

from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    IncompleteReadError,
    ResourceExistsError,
    ServiceRequestError,
)
from azure.storage.blob import BlobBlock, BlobServiceClient, ContentSettings

from foundry_api.config import BlobSettings
from foundry_api.config.tunables import get_tunables

logger = logging.getLogger(__name__)


class BlobModifiedError(Exception):
    """The blob no longer matches the ETag it was pinned to (``video.modified``)."""


class BlobStorageError(Exception):
    """A blob operation that failed (transport, auth, or server error).

    Routes map this to a 503 (degraded store). A *missing* blob is NOT this
    error — ``exists``/``download`` return False / raise ``FileNotFoundError``
    so callers can distinguish 404 from 503.
    """


def _is_transient(exc: Exception) -> bool:
    """True for errors worth retrying (throttling / server / network)."""
    if isinstance(exc, (ServiceRequestError, IncompleteReadError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, HttpResponseError):
        status = getattr(exc, "status_code", None)
        return status is not None and (status == 429 or status >= 500)
    return False


def _is_missing(exc: BaseException) -> bool:
    """True for a 404 (blob/container not found)."""
    if isinstance(exc, HttpResponseError):
        return getattr(exc, "status_code", None) == 404
    return False


def _wrap(exc: Exception, context: str) -> BlobStorageError:
    return BlobStorageError(f"{context}: {exc}")


class BlobClient:
    """Lazily creates and caches per-container ``ContainerClient`` handles."""

    def __init__(self, settings: BlobSettings) -> None:
        self._settings = settings
        self._credential = None
        if settings.auth_mode == "managed_identity":
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential()
            self._service_client = BlobServiceClient(
                account_url=settings.account_url,
                credential=self._credential,
            )
        elif settings.connection_string:
            self._service_client = BlobServiceClient.from_connection_string(
                settings.connection_string
            )
        else:
            raise ValueError("Blob connection string is required in connection_string mode")
        self._retry_max = max(1, settings.retry_max_attempts)
        self._retry_backoff = settings.retry_backoff_seconds
        self._containers: dict[str, Any] = {}

    # -- container handling -------------------------------------------------

    def _container(self, name: str):
        client = self._containers.get(name)
        if client is None:
            client = self._service_client.get_container_client(name)
            self._containers[name] = client
        return client

    def ensure_containers(self, names: Iterable[str]) -> None:
        """Idempotently create every container (a no-op when it exists)."""
        for name in names:
            try:
                self._service_client.create_container(name)
                logger.info("Created blob container %s", name)
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 409:
                    continue  # already exists
                raise _wrap(exc, f"create container {name}") from exc
            except Exception as exc:  # noqa: BLE001
                raise _wrap(exc, f"create container {name}") from exc

    def ensure_cors(self, container: str, origins: Iterable[str]) -> None:
        """Best-effort: allow the frontend origin(s) to PUT/GET blobs.

        The presigned direct-to-blob upload requires the browser to PUT the
        file body straight to the blob store, so the account must send CORS
        headers for the frontend origin. azure-storage-blob 12.25.0 exposes
        CORS only at the account level (``set_service_properties``), so the
        rule applies to all containers. Existing rules are preserved and a
        rule for our origins is added only when absent. This is best-effort:
        a failure (e.g. the account disallows programmatic CORS changes) is
        logged, not raised — the operator can configure CORS manually on the
        storage account.
        """
        from azure.storage.blob import CorsRule

        origin_list = [o for o in origins if o]
        if not origin_list:
            return

        def _rule_origins(rule) -> set[str]:
            # get_service_properties returns allowed_origins as a comma-separated
            # string, not a list.
            raw = rule.allowed_origins
            if isinstance(raw, str):
                return {o.strip() for o in raw.split(",") if o.strip()}
            return set(raw or [])

        try:
            props = self._service_client.get_service_properties()
            existing = list(props.get("cors") or [])
            if not any(set(origin_list) <= _rule_origins(rule) for rule in existing):
                existing.append(
                    CorsRule(
                        allowed_origins=origin_list,
                        allowed_methods=["GET", "PUT", "HEAD"],
                        exposed_headers=["*"],
                        allowed_headers=["*"],
                        max_age_in_seconds=86400,
                    )
                )
            self._service_client.set_service_properties(cors=existing)
            logger.info("Ensured account CORS for %s (container %s)", origin_list, container)
        except Exception as exc:  # noqa: BLE001 - best-effort, never block boot
            logger.warning(
                "Could not set CORS on the blob account (%s: %s). Configure CORS "
                "manually on the storage account for the presigned upload to work "
                "from the browser.",
                type(exc).__name__, exc,
            )

    def _execute(self, operation: Callable[[], Any], context: str) -> Any:
        """Run a synchronous blob op with bounded transient retries."""
        attempt = 0
        while True:
            try:
                return operation()
            except ClientAuthenticationError as exc:
                raise _wrap(exc, context) from exc  # not retryable
            except Exception as exc:  # noqa: BLE001 - classify then retry/raise
                if not _is_transient(exc) or attempt >= self._retry_max:
                    raise _wrap(exc, context) from exc
                delay = self._retry_backoff * (2 ** attempt)
                logger.warning(
                    "Transient blob error (%s, attempt %d/%d): %s — retrying in %.2fs",
                    context, attempt + 1, self._retry_max, exc, delay,
                )
                time.sleep(delay)
                attempt += 1

    # -- health -------------------------------------------------------------

    def health_check(self) -> bool:
        """True when the blob store is reachable (container probe)."""
        try:
            self._execute(
                lambda: self._container(
                    self._settings.video_container
                ).get_container_properties(),
                "health_check",
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    # -- upload -------------------------------------------------------------

    def upload_stream(
        self,
        stream: BinaryIO,
        container: str,
        key: str,
        content_type: str | None = None,
        size_hint: int | None = None,
    ) -> int:
        """Upload a binary stream to ``container/key``. Returns bytes written.

        Uses the SDK's chunked upload (no full buffering). ``size_hint`` is the
        known content length when available (it enables a single PUT instead of
        block staging).
        """
        content = ContentSettings(content_type=content_type) if content_type else None

        def _op() -> int:
            blob = self._container(container).get_blob_client(key)
            if size_hint is not None:
                blob.upload_blob(
                    stream,
                    length=size_hint,
                    content_settings=content,
                    overwrite=True,
                )
                return size_hint
            blob.upload_blob(stream, content_settings=content, overwrite=True)
            # Without a length the SDK stages blocks; read back the size.
            props = blob.get_blob_properties()
            return int(props.size or 0)

        return self._execute(_op, f"upload {container}/{key}")

    def upload_bytes(
        self, data: bytes, container: str, key: str, content_type: str | None = None
    ) -> int:
        """Upload an in-memory byte buffer. Returns the byte count."""
        return self.upload_stream(
            io.BytesIO(data), container, key, content_type=content_type, size_hint=len(data)
        )

    # -- download -----------------------------------------------------------

    def exists(self, container: str, key: str) -> bool:
        """True when the blob exists. Raises BlobStorageError if the store is down."""
        try:
            return self._execute(
                lambda: self._container(container).get_blob_client(key).exists(),
                f"exists {container}/{key}",
            )
        except BlobStorageError:
            raise
        except Exception as exc:  # noqa: BLE001
            if _is_missing(exc):
                return False
            raise _wrap(exc, f"exists {container}/{key}") from exc

    def download(self, container: str, key: str, dest: Path, *, etag: str | None = None) -> int:
        """Stream a blob to a local file. Returns the byte count.

        With ``etag`` the download is conditional (``If-Match``): if the blob
        changed since that version, ``BlobModifiedError`` is raised and nothing
        is kept. This pins the bytes a probe validated.

        Raises ``FileNotFoundError`` when the blob is missing (404) so callers
        can distinguish a missing object from a down store (BlobStorageError).
        """
        dest.parent.mkdir(parents=True, exist_ok=True)

        def _op() -> int:
            blob = self._container(container).get_blob_client(key)
            with dest.open("wb") as out:
                if etag:
                    from azure.core import MatchConditions

                    quoted = etag if etag.startswith(('"', "W/")) else f'"{etag}"'
                    data = blob.download_blob(etag=quoted, match_condition=MatchConditions.IfNotModified)
                else:
                    data = blob.download_blob()
                written = 0
                for chunk in data.chunks():
                    out.write(chunk)
                    written += len(chunk)
                return written

        try:
            return self._execute(_op, f"download {container}/{key}")
        except BlobStorageError as exc:
            dest.unlink(missing_ok=True)
            if _is_missing(exc.__cause__ or exc):
                raise FileNotFoundError(f"blob not found: {container}/{key}") from exc
            if getattr(exc.__cause__ or exc, "status_code", None) == 412:
                raise BlobModifiedError(f"blob changed since it was checked: {container}/{key}") from exc
            raise

    def download_bytes(self, container: str, key: str) -> bytes:
        """Download a blob fully into memory (small files only)."""

        def _op() -> bytes:
            blob = self._container(container).get_blob_client(key)
            return blob.download_blob().readall()

        try:
            return self._execute(_op, f"download_bytes {container}/{key}")
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                raise FileNotFoundError(f"blob not found: {container}/{key}") from exc
            raise

    def get_size(self, container: str, key: str) -> int | None:
        """Return the blob's size in bytes, or None when it does not exist."""
        try:
            props = self._execute(
                lambda: self._container(container).get_blob_client(key).get_blob_properties(),
                f"get_size {container}/{key}",
            )
            return int(props.size)
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                return None
            raise

    def download_range(
        self, container: str, key: str, offset: int, length: int
    ) -> bytes:
        """Download a byte range ``[offset, offset+length)`` of a blob.

        Used by the HTTP Range video-serving route. Raises ``FileNotFoundError``
        when the blob is missing.
        """

        def _op() -> bytes:
            blob = self._container(container).get_blob_client(key)
            data = blob.download_blob(offset=offset, length=length)
            return data.readall()

        try:
            return self._execute(_op, f"download_range {container}/{key}")
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                raise FileNotFoundError(f"blob not found: {container}/{key}") from exc
            raise

    def stage_block(self, container: str, key: str, block_id: str, data: BinaryIO, size: int | None = None) -> None:
        """Stage one block of a block-blob upload (``PUT ...?comp=block``).

        ``block_id`` is the base64 name the client will commit; ``size`` is the
        exact byte count (the SDK needs it to skip buffering). The blob does
        not exist until the block list is committed.
        """

        def _op() -> None:
            blob = self._container(container).get_blob_client(key)
            blob.stage_block(block_id, data, size)

        self._execute(_op, f"stage_block {container}/{key}")

    def get_stored_blocks(self, container: str, key: str) -> list[tuple[str, int | None]]:
        """The uncommitted blocks of a block-blob as ``[(block_id, size)]``.

        An empty list when the blob does not exist yet (a fresh upload has
        nothing stored). Used to resume an interrupted upload.
        """

        def _op() -> list[tuple[str, int | None]]:
            blob = self._container(container).get_blob_client(key)
            # (committed, uncommitted): blob properties cannot see uncommitted blocks, the block list can.
            _committed, uncommitted = blob.get_block_list("uncommitted")
            return [(block.id, getattr(block, "size", None)) for block in (uncommitted or [])]

        try:
            return self._execute(_op, f"get_stored_blocks {container}/{key}")
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                return []
            raise

    def commit_block_list(self, container: str, key: str, block_ids: list[str], content_type: str | None = None) -> None:
        """Commit the staged blocks of a block-blob (``PUT ...?comp=blocklist``).

        ``block_ids`` are the base64 names in the order they make up the blob.
        After this the blob exists (a missing block raises ``BlobStorageError``
        and the staged blocks stay for a retry).
        """

        def _op() -> None:
            blob = self._container(container).get_blob_client(key)
            settings = ContentSettings(content_type=content_type) if content_type else None
            blob.commit_block_list([BlobBlock(block_id=block_id) for block_id in block_ids], content_settings=settings)

        self._execute(_op, f"commit_block_list {container}/{key}")

    # -- move ---------------------------------------------------------------

    def get_properties(self, container: str, key: str) -> dict[str, Any] | None:
        """``{size, etag, content_type}`` of a blob, or None when it does not exist."""
        try:
            props = self._execute(
                lambda: self._container(container).get_blob_client(key).get_blob_properties(),
                f"get_properties {container}/{key}",
            )
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                return None
            raise
        content = getattr(props, "content_settings", None)
        return {
            "size": int(props.size),
            "etag": str(props.etag).strip('"'),
            "content_type": getattr(content, "content_type", None),
        }

    # -- locks (blob leases) -------------------------------------------------

    def acquire_lock(self, container: str, key: str, seconds: int = 30) -> str | None:
        """Take a short exclusive lock on ``container/key`` (a blob lease).

        Returns the lease id, or None when another holder has it. Lease
        durations are 15-60 seconds; the holder must :meth:`renew_lock` before
        they run out, and a crashed holder simply stops renewing.
        """
        from azure.storage.blob import BlobLeaseClient

        blob = self._container(container).get_blob_client(key)

        def attempt() -> str | None:
            try:
                if not blob.exists():
                    blob.upload_blob(b"", overwrite=False)
            except ResourceExistsError:
                pass
            try:
                lease = BlobLeaseClient(blob)
                lease.acquire(lease_duration=max(15, min(60, seconds)))
                return lease.id
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 409:
                    return None
                raise

        return self._execute(attempt, f"acquire_lock {container}/{key}")

    def renew_lock(self, container: str, key: str, lease_id: str) -> bool:
        """Extend a lock this process holds. False when it was lost."""
        from azure.storage.blob import BlobLeaseClient

        blob = self._container(container).get_blob_client(key)

        def attempt() -> bool:
            try:
                BlobLeaseClient(blob, lease_id=lease_id).renew()
                return True
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) in (404, 409, 412):
                    return False
                raise

        return self._execute(attempt, f"renew_lock {container}/{key}")

    def release_lock(self, container: str, key: str, lease_id: str) -> None:
        """Give a lock back early (best effort; it expires on its own anyway)."""
        from azure.storage.blob import BlobLeaseClient

        try:
            BlobLeaseClient(
                self._container(container).get_blob_client(key), lease_id=lease_id
            ).release()
        except Exception:  # noqa: BLE001 - expiry covers a failed release
            logger.debug("release_lock %s/%s failed", container, key, exc_info=True)

    def copy(self, src_container: str, src_key: str, dest_container: str, dest_key: str) -> None:
        """Server-side copy between containers of this account (no bytes pass
        through the API). Waits for completion; a failed copy raises and leaves
        the source intact."""

        def _op() -> None:
            src = self._container(src_container).get_blob_client(src_key)
            dest = self._container(dest_container).get_blob_client(dest_key)
            started = dest.start_copy_from_url(src.url)
            # A copy inside one account normally finishes at once and says so: no need to ask again.
            if (started or {}).get("copy_status") == "success":
                return
            import time as _time

            for _ in range(max(1, int(get_tunables().blob_copy_timeout_seconds / 0.5))):
                props = dest.get_blob_properties()
                status = getattr(props.copy, "status", None) if getattr(props, "copy", None) else None
                if status in (None, "success"):
                    return
                if status in ("failed", "aborted"):
                    raise BlobStorageError(f"copy failed for {dest_key}")
                _time.sleep(0.5)
            raise BlobStorageError(f"copy did not complete for {dest_key}")

        self._execute(_op, f"copy {src_container}/{src_key} -> {dest_container}/{dest_key}")

    def move(self, container: str, src_key: str, dest_key: str) -> bool:
        """Relocate a blob within a container (``src_key`` → ``dest_key``).

        Implemented as a server-side copy followed by a delete of the source.
        Returns True when the source existed and was moved, False when the
        source was absent. A failed copy leaves the source intact (no partial
        move) and raises ``BlobStorageError``.
        """
        if not self.exists(container, src_key):
            return False

        def _op() -> None:
            src = self._container(container).get_blob_client(src_key)
            dest = self._container(container).get_blob_client(dest_key)
            # Server-side copy (same account) — no data through the API.
            dest.start_copy_from_url(src.url)
            # Poll until the copy completes (bounded). A fresh copy reports
            # copy_status as None/pending until the service flips it to success.
            import time as _time

            for _ in range(max(1, int(get_tunables().blob_copy_timeout_seconds / 0.5))):
                props = dest.get_blob_properties()
                status = getattr(props, "copy_status", None)
                if status == "success":
                    return
                if status == "failed":
                    raise BlobStorageError(f"copy failed for {dest_key}")
                _time.sleep(0.5)
            raise BlobStorageError(f"copy did not complete for {dest_key}")

        self._execute(_op, f"move {container}/{src_key} -> {dest_key}")
        # Delete the source only after a confirmed copy.
        self.delete(container, src_key)
        return True

    # -- delete -------------------------------------------------------------

    def delete(self, container: str, key: str) -> bool:
        """Delete a single blob. Returns True if it existed, False if absent."""
        try:
            self._execute(
                lambda: self._container(container).get_blob_client(key).delete_blob(),
                f"delete {container}/{key}",
            )
            return True
        except BlobStorageError as exc:
            if _is_missing(exc.__cause__ or exc):
                return False
            raise

    def delete_prefix(self, container: str, prefix: str) -> int:
        """Delete every blob under ``prefix``. Returns the number deleted."""
        deleted = 0
        for blob in self.list_blobs(container, prefix):
            self.delete(container, blob["name"])
            deleted += 1
        return deleted

    # -- list ---------------------------------------------------------------

    def list_blobs(
        self, container: str, prefix: str = ""
    ) -> list[dict[str, Any]]:
        """List blobs under ``prefix`` as ``[{name, size, last_modified}]``."""

        def _op() -> list[dict[str, Any]]:
            results = []
            for item in self._container(container).list_blobs(name_starts_with=prefix or None):
                results.append(
                    {
                        "name": item.name,
                        "size": int(item.size or 0),
                        "last_modified": item.last_modified,
                    }
                )
            return results

        return self._execute(_op, f"list {container}/{prefix}")

    # -- SAS (presigned) URLs ----------------------------------------------

    def _account_key(self) -> str | None:
        """The account key from the service client's credential, if any.

        ``from_connection_string`` yields a ``SharedKeyCredentialPolicy``
        (attribute ``account_key``); an explicit ``SharedKeyCredential``
        exposes ``key``.
        """
        cred = self._service_client.credential
        for attr in ("account_key", "key"):
            value = getattr(cred, attr, None)
            if isinstance(value, str) and value:
                return value
        return None

    def _sas_protocol(self) -> str | None:
        """``https`` when the store itself is served over TLS (cloud), so a
        leaked URL can't be replayed in clear text. Local Azurite is plain http,
        where forcing https would make every URL unusable."""
        url = str(getattr(self._service_client, "url", "") or "")
        return "https" if url.lower().startswith("https://") else None

    def _blob_sas(self, container: str, key: str, permissions, expiry: datetime) -> str:
        from azure.storage.blob import generate_blob_sas

        account_name = self._service_client.account_name
        assert account_name is not None, "blob service client has no account name"
        account_key = self._account_key()
        # Backdate the start to tolerate clock skew between API and storage.
        start = datetime.now(timezone.utc) - timedelta(minutes=5)
        protocol = self._sas_protocol()
        if account_key:
            return generate_blob_sas(
                account_name=account_name,
                container_name=container,
                blob_name=key,
                account_key=account_key,
                permission=permissions,
                expiry=expiry,
                start=start,
                protocol=protocol,
            )

        delegation_key = self._delegation_key(expiry)
        return generate_blob_sas(
            account_name=account_name,
            container_name=container,
            blob_name=key,
            user_delegation_key=delegation_key,
            permission=permissions,
            expiry=expiry,
            start=start,
            protocol=protocol,
        )

    def _delegation_key(self, expiry: datetime):
        """A user-delegation key valid at least until ``expiry``.

        Asking storage for a key is a network call, and a job list mints a link
        per card, so one key (valid for an hour) is reused until it can no longer
        cover the requested expiry.
        """
        cached = getattr(self, "_delegation_cache", None)
        if cached is not None and cached[1] >= expiry:
            return cached[0]
        now = datetime.now(timezone.utc)
        key_expiry = max(expiry, now + timedelta(hours=1))
        fetched = self._execute(
            lambda: self._service_client.get_user_delegation_key(
                key_start_time=now - timedelta(minutes=5),
                key_expiry_time=key_expiry,
            ),
            "get user delegation key",
        )
        self._delegation_cache = (fetched, key_expiry)
        return fetched

    def _public_url(self, url: str) -> str:
        """Rewrite a blob URL's host to the browser-reachable public host.

        Inside Docker the API mints URLs against the internal store host
        (e.g. ``azurite``), which the browser cannot resolve. The SAS
        signature is computed over the account *name* in the path (and the
        query), never the host, so swapping only the ``scheme://host[:port]``
        prefix keeps the URL valid. A no-op when the public URL is unset or
        the host already matches.
        """
        public = (self._settings.public_account_url or "").strip()
        if not public:
            return url
        try:
            from urllib.parse import urlsplit, urlunsplit

            pub = urlsplit(public)
            cur = urlsplit(url)
            if pub.scheme and pub.hostname and (pub.scheme, pub.hostname, pub.port) != (
                cur.scheme,
                cur.hostname,
                cur.port,
            ):
                netloc = pub.hostname or ""
                if pub.port:
                    netloc = f"{netloc}:{pub.port}"
                return urlunsplit((pub.scheme, netloc, cur.path, cur.query, cur.fragment))
        except Exception:  # noqa: BLE001 - never break URL minting on a bad config
            logger.warning("Could not rewrite blob URL host to %s; using original", public)
        return url

    def generate_upload_sas(
        self, container: str, key: str, expiry_seconds: int | None = None, *, allow_read: bool = False
    ) -> str:
        """A presigned URL the browser can ``PUT`` the file body to directly.

        Grants write + create on the single blob for the TTL. The browser
        uploads straight to the blob store (CORS must allow the frontend
        origin); the API never proxies the bytes.
        """
        from azure.storage.blob import BlobSasPermissions

        ttl = expiry_seconds or self._settings.signed_url_ttl_seconds
        sas = self._blob_sas(
            container,
            key,
            BlobSasPermissions(write=True, create=True, read=allow_read),
            datetime.now(timezone.utc) + timedelta(seconds=ttl),
        )
        url = self._container(container).get_blob_client(key).url
        sep = "&" if "?" in url else "?"
        return self._public_url(f"{url}{sep}{sas}")

    def generate_download_sas(
        self, container: str, key: str, expiry_seconds: int | None = None, *, internal: bool = False
    ) -> str:
        """A presigned read URL for a blob (dataset previews / video serving)."""
        from azure.storage.blob import BlobSasPermissions

        ttl = expiry_seconds or self._settings.signed_url_ttl_seconds
        sas = self._blob_sas(
            container,
            key,
            BlobSasPermissions(read=True),
            datetime.now(timezone.utc) + timedelta(seconds=ttl),
        )
        url = self._container(container).get_blob_client(key).url
        sep = "&" if "?" in url else "?"
        full = f"{url}{sep}{sas}"
        # ``internal`` links are for workers on the same network: the browser
        # facing host rewrite would point them somewhere they cannot reach.
        return full if internal else self._public_url(full)


__all__ = ["BlobClient", "BlobStorageError", "BlobModifiedError"]
