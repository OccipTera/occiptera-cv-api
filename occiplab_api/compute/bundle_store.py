"""The private store of signed runtime bundles, and what a connector is given from it (design 04 section 6, 06 section 4).

Layout of the private container (written only by the bundle publish job, never by this API)::

    {role}/{version}/{platform}/manifest.json      the manifest, exactly the bytes that were signed
    {role}/{version}/{platform}/manifest.sig       the detached signature (raw bytes)
    layers/{sha256}                                one layer, named by its digest: the shared base layer is stored once
    {role}/{version}/code.key                      the content key of that version's encrypted code layer (base64 text)

``bundles.yaml`` (release data, written by the same job) names the version a role uses and the SHA-256 of its manifest. The API
never trusts the store over that digest: a manifest whose digest differs is not served. The code key is given only inside an assignment
(never in a link, never in a log), and only to the connector that was just assigned the run.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
from typing import Any

from occiplab_api.compute.artifact_links import LinkIssuer, LinkLimitReached
from occiplab_api.compute.workloads import bundle_for

logger = logging.getLogger(__name__)

BUNDLE_CONTAINER = "compute-bundles"
_ROLE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_PLATFORM = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_DIGEST = re.compile(r"^[a-f0-9]{64}$")


class BundleUnavailable(Exception):
    """A bundle is published but the store cannot serve it right now or does not match what was published (HTTP 503)."""


class BundleStore:
    def __init__(self, blob_client: Any, links: LinkIssuer, container: str = BUNDLE_CONTAINER) -> None:
        self._blob = blob_client
        self._links = links
        self._container = container
        self._keys: dict[tuple[str, str], str] = {}

    async def links_for(self, role: str, platform: str, connector_id: str) -> dict[str, Any] | None:
        """The signed manifest and 30-minute links to its layers, or ``None`` when no bundle is published for this role and platform."""
        if not _ROLE.fullmatch(role) or not _PLATFORM.fullmatch(platform):
            return None
        entry = bundle_for(role)
        platforms = entry["platforms"] if entry is not None else None
        if entry is None or not isinstance(platforms, list) or platform not in platforms:
            return None
        version = str(entry["version"])
        base = f"{role}/{version}/{platform}"

        manifest_bytes = await self._read(f"{base}/manifest.json")
        if hashlib.sha256(manifest_bytes).hexdigest() != str(entry["manifestSha256"]):
            logger.error("The stored manifest of %s %s (%s) does not match the published digest", role, version, platform)
            raise BundleUnavailable()
        try:
            layers = json.loads(manifest_bytes)["layers"]
            for layer in layers:
                if not _DIGEST.fullmatch(str(layer["sha256"])):
                    raise ValueError("layer digest")
        except (ValueError, KeyError, TypeError) as exc:
            logger.error("The stored manifest of %s %s (%s) cannot be read", role, version, platform)
            raise BundleUnavailable() from exc

        names = [f"{base}/manifest.json", f"{base}/manifest.sig", *[f"layers/{layer['sha256']}" for layer in layers]]
        try:
            urls, expires_at = await self._links.sign(f"bundle:{connector_id}", self._container, names, "read")
        except LinkLimitReached as exc:
            raise BundleUnavailable() from exc
        return {
            "role": role, "version": version, "platform": platform, "manifestSha256": str(entry["manifestSha256"]),
            "manifest": {"url": urls[f"{base}/manifest.json"]},
            "signature": {"url": urls[f"{base}/manifest.sig"]},
            "layers": [
                {
                    "name": str(layer["name"]), "kind": str(layer["kind"]), "sha256": str(layer["sha256"]),
                    "sizeBytes": int(layer["sizeBytes"]), "url": urls[f"layers/{layer['sha256']}"],
                }
                for layer in layers
            ],
            "expiresAt": expires_at,
        }

    async def key_for(self, role: str) -> str | None:
        """The content key of the published bundle's code layer (base64), or ``None`` when no bundle is published for the role.

        A published bundle without a readable key raises :class:`BundleUnavailable`: the run is then not handed out, instead of being
        handed out to fail on the machine.
        """
        entry = bundle_for(role)
        if entry is None:
            return None
        version = str(entry["version"])
        cached = self._keys.get((role, version))
        if cached is not None:
            return cached
        text = (await self._read(f"{role}/{version}/code.key")).decode("ascii", "ignore").strip()
        try:
            if len(base64.b64decode(text, validate=True)) < 16:
                raise ValueError("too short")
        except ValueError as exc:
            logger.error("The stored code key of %s %s is not a key", role, version)
            raise BundleUnavailable() from exc
        self._keys[(role, version)] = text
        return text

    async def _read(self, name: str) -> bytes:
        try:
            return await asyncio.to_thread(self._blob.download_bytes, self._container, name)
        except Exception as exc:  # noqa: BLE001 - a store problem is "unavailable", never a 500 with details
            logger.error("Could not read %s from the bundle store", name)
            raise BundleUnavailable() from exc


__all__ = ["BUNDLE_CONTAINER", "BundleStore", "BundleUnavailable"]
