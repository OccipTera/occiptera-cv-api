"""The video route is reachable without a bearer token only with a playback ticket (the <video> element cannot send one)."""

from types import SimpleNamespace

from occiplab_api.auth.pipeline import _is_ticketed_video


def _request(method: str, path: str, query: dict[str, str] | None = None):
    return SimpleNamespace(method=method, url=SimpleNamespace(path=path), query_params=query or {})


def test_only_a_ticketed_read_of_a_jobs_video_skips_the_bearer_gate():
    assert _is_ticketed_video(_request("GET", "/api/v1/jobs/1001/video", {"ticket": "abc"}))
    assert _is_ticketed_video(_request("HEAD", "/api/v1/jobs/1001/video", {"ticket": "abc"}))
    assert not _is_ticketed_video(_request("GET", "/api/v1/jobs/1001/video"))  # no ticket: sign-in required
    assert not _is_ticketed_video(_request("POST", "/api/v1/jobs/1001/video", {"ticket": "abc"}))
    assert not _is_ticketed_video(_request("GET", "/api/v1/jobs/1001/scrub", {"ticket": "abc"}))
    assert not _is_ticketed_video(_request("GET", "/api/v1/jobs/1001/video/extra", {"ticket": "abc"}))
    assert not _is_ticketed_video(_request("GET", "/api/v1/jobs/1001/dataset/files/content", {"ticket": "abc"}))
