"""Plan 09: tunables are validated, documented and in sync with the docs."""

from pathlib import Path

import pytest

from foundry_api.config.tunables import TUNABLES, load_tunables, render_reference

REPO = Path(__file__).resolve().parents[3]


def test_defaults_load():
    t = load_tunables({})
    assert t.first_job_id == 1001
    assert t.allowed_video_extensions == (".mp4", ".webm", ".mov")


def test_override_is_parsed():
    t = load_tunables({"THUMBNAIL_MAX_WIDTH": "320", "ALLOWED_VIDEO_EXTENSIONS": "mkv, .AVI"})
    assert t.thumbnail_max_width == 320
    assert t.allowed_video_extensions == (".mkv", ".avi")


@pytest.mark.parametrize(
    "env",
    [
        {"THUMBNAIL_MAX_WIDTH": "abc"},
        {"THUMBNAIL_JPEG_QUALITY": "0"},
        {"THUMBNAIL_JPEG_QUALITY": "101"},
        {"QC_MAX_MASK_AREA_RATIO": "2"},
        {"JOBS_PAGE_DEFAULT": "500", "JOBS_PAGE_MAX": "100"},
        {"ALLOWED_VIDEO_EXTENSIONS": " , "},
    ],
)
def test_bad_values_fail_with_the_variable_name(env):
    with pytest.raises(ValueError):
        load_tunables(env)


def test_error_names_the_variable():
    with pytest.raises(ValueError, match="TRACKING_STALL_TIMEOUT_SECONDS"):
        load_tunables({"TRACKING_STALL_TIMEOUT_SECONDS": "1"})


def test_every_tunable_is_in_env_example():
    text = (REPO / "backend" / ".env.example").read_text(encoding="utf-8")
    missing = [t.env for t in TUNABLES if t.env not in text]
    assert not missing, f"Add to backend/.env.example: {missing}"


def test_generated_reference_is_up_to_date():
    doc = (REPO / "docs" / "configuration.md").read_text(encoding="utf-8")
    assert doc == render_reference(), (
        "docs/configuration.md is stale — run: python -m foundry_api.config.tunables"
    )
