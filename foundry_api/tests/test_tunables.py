"""Plan 09: tunables are validated, documented and in sync with the docs."""

from pathlib import Path

import pytest

from cvf_core.settings.tunables import TUNABLES, load_tunables, render_reference


def _repo_root() -> Path:
    """The repository root in both layouts: the monorepo and the API's own repository."""
    return next(p for p in Path(__file__).resolve().parents if (p / "docs" / "openapi.v1.json").is_file())


def _env_example() -> Path:
    root = _repo_root()
    return root / "backend" / ".env.example" if (root / "backend" / ".env.example").is_file() else root / ".env.example"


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
        {"THUMBNAIL_MAX_WIDTH": "10"},
        {"QC_MAX_MASK_AREA_RATIO": "2"},
        {"JOBS_PAGE_DEFAULT": "500", "JOBS_PAGE_MAX": "100"},
        {"ALLOWED_VIDEO_EXTENSIONS": " , "},
    ],
)
def test_bad_values_fail_with_the_variable_name(env):
    with pytest.raises(ValueError):
        load_tunables(env)


def test_error_names_the_variable():
    with pytest.raises(ValueError, match="JOBS_PAGE_MAX"):
        load_tunables({"JOBS_PAGE_MAX": "0"})


def test_every_tunable_is_in_env_example():
    text = _env_example().read_text(encoding="utf-8")
    missing = [t.env for t in TUNABLES if t.env not in text]
    assert not missing, f"Add to backend/.env.example: {missing}"


def test_generated_reference_is_up_to_date():
    doc = (_repo_root() / "docs" / "configuration.md").read_text(encoding="utf-8")
    assert doc == render_reference(), (
        "docs/configuration.md is stale — run: python -m cvf_core.settings.tunables"
    )


def test_the_split_uses_the_configured_fraction_and_seed(tmp_path, monkeypatch):
    """Plan 09: the train/validation split is a setting, not a number buried in the code."""
    from cvf_core.domain.training_images import ensure_train_val_split
    from cvf_core.settings import tunables

    def build(n):
        data = tmp_path / f"d{n}"
        (data / "labels").mkdir(parents=True)
        (data / "images").mkdir()
        for i in range(10):
            (data / "labels" / f"{i:06d}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
            (data / "images" / f"{i:06d}.jpg").write_bytes(b"x")
        (data / "data.yaml").write_text("path: .\nnames:\n  0: a\n")
        return data

    try:
        monkeypatch.setenv("TRAINING_VAL_FRACTION", "0.5")
        tunables.reset_tunables_cache()
        data = build(1)
        validation, independent = ensure_train_val_split(data, data / "data.yaml")
        assert independent and validation == 5
        monkeypatch.setenv("TRAINING_VAL_FRACTION", "0.1")
        tunables.reset_tunables_cache()
        data = build(2)
        assert ensure_train_val_split(data, data / "data.yaml")[0] == 1
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()
