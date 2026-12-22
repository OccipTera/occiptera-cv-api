"""One storage read per video request: byte ranges, their cap and validators (RFC 9110)."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from email.utils import format_datetime

from fastapi import HTTPException, Response
from fastapi.responses import StreamingResponse

from cvf_core.blob.client import BlobClient, BlobRangeError, BlobStorageError, RangeStream
from occiplab_api.errors import STORAGE_UNAVAILABLE

# At most 18 digits: a longer position is past the end of any blob and would not fit what storage accepts.
_RANGE = re.compile(r"([0-9]{0,18})-([0-9]{0,18})")
_NOT_FOUND = "No video for this job."


def parse_range(header: str | None) -> tuple[int | None, int | None] | None:
    """``(first, last)`` of the first range of a ``bytes=`` header, inclusive; ``None`` when there is no byte range.

    ``(None, n)`` is the last ``n`` bytes. Raises ``ValueError`` for a byte range that can never be satisfied.
    """
    if not header or not header.startswith("bytes="):
        return None
    match = _RANGE.fullmatch(header[6:].split(",")[0].strip())
    if match is None:
        raise ValueError("malformed range")
    first = int(match[1]) if match[1] else None
    last = int(match[2]) if match[2] else None
    if first is None and not last:
        raise ValueError("empty suffix range")
    if first is not None and last is not None and last < first:
        raise ValueError("range ends before it starts")
    return first, last


def _http_date(value: datetime) -> str:
    return format_datetime(value.astimezone(timezone.utc), usegmt=True)


def _still_current(if_range: str, stream: RangeStream) -> bool:
    """Strong comparison only: a weak tag never matches, and a date must be the exact ``Last-Modified``."""
    if if_range.startswith('"'):
        return if_range == f'"{stream.etag}"'
    return if_range == _http_date(stream.last_modified)


async def video_response(
    blob: BlobClient, container: str, key: str, *, range_header: str | None, if_range: str | None,
    cap: int, media_type: str, max_age: int,
) -> Response:
    """The blob's bytes, never more than ``cap`` per request.

    A missing or longer range gets at most ``cap`` bytes as a 206 with an exact ``Content-Range``; a 200 is sent
    only when that is the whole file. One storage call, except for a suffix range (the size is needed first),
    a stale ``If-Range`` (read again from the start) and a 416 whose size storage did not say.
    """

    async def size_of() -> int:
        props = await asyncio.to_thread(blob.get_properties, container, key)
        if props is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return int(props["size"])

    async def unsatisfiable(size: int | None) -> HTTPException:
        if size is None:
            size = await size_of()
        return HTTPException(status_code=416, headers={"Content-Range": f"bytes */{size}"})

    async def open_at(offset: int, length: int) -> RangeStream:
        return await asyncio.to_thread(blob.open_range_stream, container, key, offset, length)

    try:
        try:
            wanted = parse_range(range_header)
        except ValueError:
            raise await unsatisfiable(None) from None
        stream: RangeStream | None = None
        if wanted is not None:
            first, last = wanted
            if first is None:  # the last N bytes
                size = await size_of()
                if size == 0:
                    raise await unsatisfiable(0)
                first = max(0, size - (last or 0))
                last = None
            length = cap if last is None else min(cap, last - first + 1)
            try:
                stream = await open_at(first, length)
            except BlobRangeError as exc:
                if not if_range:
                    raise await unsatisfiable(exc.size) from None
                wanted = None
            if stream is not None and if_range and not _still_current(if_range, stream):
                stream, wanted = None, None  # the file changed: the range no longer means anything
        if stream is None:
            try:
                stream = await open_at(0, cap)
            except BlobRangeError as exc:
                if exc.size != 0:
                    raise
                return Response(content=b"", media_type=media_type, headers={"Accept-Ranges": "bytes"})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc

    partial = wanted is not None or stream.length < stream.size
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(stream.length),
        "ETag": f'"{stream.etag}"',
        "Last-Modified": _http_date(stream.last_modified),
        "Cache-Control": f"private, max-age={max_age}",
        "X-Content-Type-Options": "nosniff",
    }
    if partial:
        headers["Content-Range"] = f"bytes {stream.offset}-{stream.offset + stream.length - 1}/{stream.size}"
    return StreamingResponse(stream.chunks, status_code=206 if partial else 200, media_type=media_type, headers=headers)


__all__ = ["parse_range", "video_response"]
