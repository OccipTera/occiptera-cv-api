"""Platform hardening middleware.

* ``UnhandledErrorMiddleware`` — answers an unhandled error inside the CORS and
  security-header layers, so the browser can read the 500.
* ``SecurityHeadersMiddleware`` — nosniff, referrer policy, HSTS over TLS and
  ``Cache-Control: no-store`` on responses that do not set their own caching.
* ``BodySizeLimitMiddleware`` — rejects oversized request bodies with a 413
  problem response, both by ``Content-Length`` and while streaming.
* ``RateLimitMiddleware`` — per-user (else per-IP) sliding-window limits with
  separate read and command budgets; 429 + ``Retry-After`` when exceeded.
  Video reads made with a playback ticket have their own, larger budget per
  user, because the player asks for the video in many small ranges.
  State is per process; a Redis-backed limiter is the intended replacement.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from occiplab_api.api.problem import problem_response
from occiplab_api.auth.pipeline import ticketed_video_job_id
from occiplab_api.services import playback_ticket

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Never rate limited: orchestrator probes.
UNLIMITED_PATHS = frozenset({"/", "/health/live", "/health/ready", "/frames/health"})


class UnhandledErrorMiddleware:
    """Turns an exception nothing else handled into a response.

    Starlette's own catch-all runs outside every user middleware, so its 500
    carries no CORS headers and a cross-origin browser cannot read it. Register
    this inside ``CORSMiddleware`` and ``SecurityHeadersMiddleware``. Once a
    response has started it cannot be replaced, so the error is re-raised.
    """

    def __init__(self, app: ASGIApp, respond: Callable[[Scope, Exception], Response]) -> None:
        self.app = app
        self.respond = respond

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if started:
                raise
            await self.respond(scope, exc)(scope, receive, send)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        secure = scope.get("scheme") == "https" or headers.get("x-forwarded-proto") == "https"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                out = list(message.get("headers", []))
                present = {k.decode("latin-1").lower() for k, _ in out}

                def add(name: str, value: str) -> None:
                    if name not in present:
                        out.append((name.encode("latin-1"), value.encode("latin-1")))

                add("x-content-type-options", "nosniff")
                add("referrer-policy", "no-referrer")
                add("cache-control", "no-store")
                if secure:
                    add("strict-transport-security", "max-age=31536000; includeSubDomains")
                message["headers"] = out
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int, exempt: Callable[[str], bool] | None = None) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.exempt = exempt

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return
        # Block uploads carry one video block (up to the ticket's block size,
        # which may exceed the JSON body limit); the route caps the size itself.
        if self.exempt is not None and self.exempt(scope["path"]):
            await self.app(scope, receive, send)
            return

        declared = None
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = None
                break
        if declared is not None and declared > self.max_bytes:
            await self._reject(scope, receive, send)
            return

        received = 0
        too_large = False

        async def limited_receive() -> Message:
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    too_large = True
                    # Stop feeding the app; it will see a disconnect.
                    return {"type": "http.disconnect"}
            return message

        responded = False

        async def guarded_send(message: Message) -> None:
            nonlocal responded
            if too_large and not responded:
                responded = True
                await self._reject(scope, receive, send)
                return
            if not too_large:
                await send(message)

        await self.app(scope, limited_receive, guarded_send)
        if too_large and not responded:
            await self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = problem_response(
            413, "The request body is too large.", code="request.too_large"
        )
        await response(scope, receive, send)


# Longer than any ticket the API issues, and the same cap the video route puts on its query parameter.
_MAX_TICKET_LENGTH = 2048


def _ticket_holder(request) -> int | None:
    """The user a ticketed video read is counted against: the one a genuine, unexpired ticket for that job names.

    Only the signature is checked here (no storage read), so a refused request costs nothing more. A missing, forged,
    expired or other job's ticket gives ``None``: that request stays under the ordinary read limit of its address, so
    it can neither use the larger video budget nor spend another user's. Ownership is still checked by the route.
    """
    job_id = ticketed_video_job_id(request)
    if job_id is None:
        return None
    token = request.query_params["ticket"]
    if len(token) > _MAX_TICKET_LENGTH:
        return None
    secret = request.app.state.container.settings.video_ticket_secret
    ticket = playback_ticket.verify(secret, token, job_id)
    return ticket.user_id if ticket else None


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Registered *inside* the auth middleware so the caller id is known."""

    def __init__(self, app: ASGIApp, read_per_minute: int, write_per_minute: int, video_per_minute: int | None = None) -> None:
        super().__init__(app)
        # Without a video limit of its own, ticketed video is held to the read limit, never left open.
        video = read_per_minute if video_per_minute is None else video_per_minute
        self._limits = {"read": read_per_minute, "write": write_per_minute, "video": video}
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._window = 60.0
        # Memory is bounded: a key is dropped the moment its window empties, and
        # a cheap sweep (every 1000th check, or once past 10k keys) drops the
        # rest whose newest hit is already older than the window.
        self._checks = 0

    async def dispatch(self, request, call_next):
        path = request.url.path
        if path in UNLIMITED_PATHS or request.method == "OPTIONS":
            return await call_next(request)
        bucket = "read" if request.method in READ_METHODS else "write"
        user_id = getattr(request.state, "user_id", None)
        holder = _ticket_holder(request)
        if holder is not None:
            bucket, user_id = "video", holder
        limit = self._limits[bucket]
        if limit <= 0:
            return await call_next(request)

        who = f"u:{user_id}" if user_id is not None else f"ip:{request.client.host if request.client else '-'}"
        retry_after = self._check(who, bucket, limit)
        if retry_after is not None:
            return problem_response(
                429,
                "Too many requests. Please slow down.",
                code="rate_limited",
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)

    def _check(self, who: str, bucket: str, limit: int) -> int | None:
        now = time.monotonic()
        self._checks += 1
        hits = self._hits[(who, bucket)]
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if not hits:
            # The window fully elapsed: drop the key so idle callers free memory.
            del self._hits[(who, bucket)]
        if self._checks % 1000 == 0 or len(self._hits) > 10_000:
            self._sweep(now)
        # Re-fetch after the sweep (it may have dropped the key); the local
        # reference must point at the dict's live deque before we append.
        hits = self._hits[(who, bucket)]
        if len(hits) >= limit:
            return max(1, int(self._window - (now - hits[0])) + 1)
        hits.append(now)
        return None

    def _sweep(self, now: float) -> None:
        """Drop every key that is empty or whose newest hit is older than the window."""
        stale = [k for k, dq in self._hits.items() if not dq or now - dq[-1] >= self._window]
        for k in stale:
            del self._hits[k]
