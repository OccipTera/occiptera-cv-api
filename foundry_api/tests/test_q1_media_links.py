"""Q1: unit tests for foundry_api.media_links (short-lived signed media links).

A minimal fake container (blob client + settings) drives the function directly,
so no Azurite and no full app lifespan are needed. The fake SAS URL is
deterministic; the tests assert on its *shape* (container + blob key), never on
any credential material.
"""

import asyncio
import types

import pytest

from foundry_api.blob.client import BlobStorageError
from foundry_api.media_links import media_links


class _FakeBlob:
    """Returns a deterministic ``fake://`` SAS URL and records the keys signed."""

    def __init__(self) -> None:
        self.signed: list[tuple[str, str]] = []
        self.healthy = True

    def generate_download_sas(self, container, key, expiry_seconds=None, *, internal=False):
        if not self.healthy:
            raise BlobStorageError("store is down (fake)")
        self.signed.append((container, key))
        return f"fake://blob/{container}/{key}?sig=opaque"


class _Container:
    def __init__(self, blob, video_container="source-videos") -> None:
        self.blob_client = blob
        self.settings = types.SimpleNamespace(
            blob=types.SimpleNamespace(video_container=video_container)
        )


def test_video_links_use_the_video_key_and_the_video_container():
    blob = _FakeBlob()
    container = _Container(blob)
    result = asyncio.run(media_links(container, [("1001", "abc.mp4")], "video"))
    assert result == {"1001": f"fake://blob/source-videos/1001/abc.mp4?sig=opaque"}
    assert blob.signed == [("source-videos", "1001/abc.mp4")]


def test_thumbnail_links_use_the_thumbnail_key():
    blob = _FakeBlob()
    container = _Container(blob)
    result = asyncio.run(media_links(container, [("1001", "abc.mp4")], "thumbnail"))
    assert result == {"1001": f"fake://blob/source-videos/1001/abc.mp4.jpg?sig=opaque"}
    assert blob.signed == [("source-videos", "1001/abc.mp4.jpg")]


def test_items_without_a_video_map_to_none_and_are_not_signed():
    blob = _FakeBlob()
    container = _Container(blob)
    result = asyncio.run(
        media_links(container, [("1001", "abc.mp4"), ("1002", "")], "video")
    )
    assert result["1001"] is not None
    assert result["1002"] is None
    # Only the item with a video is signed.
    assert blob.signed == [("source-videos", "1001/abc.mp4")]


def test_an_empty_item_list_returns_no_links_without_signing():
    blob = _FakeBlob()
    container = _Container(blob)
    assert asyncio.run(media_links(container, [], "video")) == {}
    assert blob.signed == []


def test_a_down_store_yields_none_for_every_link():
    blob = _FakeBlob()
    blob.healthy = False
    container = _Container(blob)
    result = asyncio.run(media_links(container, [("1001", "abc.mp4")], "video"))
    assert result == {"1001": None}


def test_a_missing_blob_client_yields_none_for_every_link():
    container = _Container(None)
    result = asyncio.run(media_links(container, [("1001", "abc.mp4")], "video"))
    assert result == {"1001": None}
