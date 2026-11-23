"""The image build files agree with the code they package (plan 10)."""

import re
from pathlib import Path

import pytest

from cvf_core.domain.catalog import load_catalog, parse_catalog

BACKEND = Path(__file__).resolve().parents[2]


def _arg(dockerfile: str, name: str) -> str:
    match = re.search(rf"^ARG {name}=(\S+)$", (BACKEND / dockerfile).read_text(encoding="utf-8"), re.M)
    assert match, f"{dockerfile} has no ARG {name}"
    return match.group(1)


def test_the_tracking_image_bakes_in_exactly_the_default_catalog_checkpoint():
    default = load_catalog().default_tracking_model
    assert _arg("Dockerfile.tracking", "SAM2_CHECKPOINT_NAME") == default.checkpoint
    assert _arg("Dockerfile.tracking", "SAM2_CHECKPOINT_URL") == default.url
    assert _arg("Dockerfile.tracking", "SAM2_CHECKPOINT_SHA256") == default.sha256


def test_every_tracking_model_can_be_downloaded_and_verified():
    for model in load_catalog().tracking_models:
        assert model.url.startswith("https://"), model.id
        assert len(model.sha256) == 64, model.id


@pytest.mark.parametrize("dockerfile", ["Dockerfile.tracking", "Dockerfile.training", "Dockerfile.api", "Dockerfile.media"])
def test_images_run_as_an_unprivileged_user(dockerfile):
    text = (BACKEND / dockerfile).read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", f"{dockerfile} must end as a non-root user"


@pytest.mark.parametrize("dockerfile", ["Dockerfile.tracking", "Dockerfile.training"])
def test_gpu_images_do_not_ship_the_cuda_toolkit(dockerfile):
    text = (BACKEND / dockerfile).read_text(encoding="utf-8")
    assert "nvidia/cuda" not in text and "build-essential" not in text


def test_a_catalog_url_needs_its_hash_and_must_be_https():
    base = "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true, %s}\ntraining_models:\n  - {id: y, name: Y}\n"
    with pytest.raises(ValueError, match="needs its 'sha256'"):
        parse_catalog(base % "url: https://x.test/a.pt")
    with pytest.raises(ValueError, match="https"):
        parse_catalog(base % ("url: http://x.test/a.pt, sha256: " + "a" * 64))
    with pytest.raises(ValueError, match="64 hex"):
        parse_catalog(base % "sha256: abc")
    assert parse_catalog(base % ("url: https://x.test/a.pt, sha256: " + "A" * 64)).tracking_models[0].sha256 == "a" * 64


def test_the_web_image_runs_unprivileged_and_takes_the_api_address_at_start():
    text = (BACKEND.parent / "web" / "Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^USER (\S+)$", text, re.M)[-1] == "101"
    script = (BACKEND.parent / "web" / "docker" / "40-write-config.sh").read_text(encoding="utf-8")
    assert "API_BASE_URL" in script and "https://" in script


def test_the_production_compose_file_needs_sign_in_and_hides_the_docs():
    text = (BACKEND / "compose.prod.yaml").read_text(encoding="utf-8")
    assert "AUTH_MODE: oidc" in text and 'AUTH_REQUIRE_PRODUCTION: "true"' in text
    assert 'API_DOCS_ENABLED: "false"' in text
    for name in ("AUTH_ISSUERS", "AUTH_CLIENT_ID", "CORS_ORIGINS", "WEB_API_BASE_URL"):
        assert f"${{{name}:?" in text, f"{name} must be required"


@pytest.mark.parametrize("dockerfile, lock", [("Dockerfile.api", "requirements_api.lock"), ("Dockerfile.media", "requirements_media.lock")])
def test_the_api_and_media_images_install_only_hashed_exact_versions(dockerfile, lock):
    text = (BACKEND / dockerfile).read_text(encoding="utf-8")
    assert f"pip install --require-hashes --no-deps -r /tmp/{lock}" in text
    body = (BACKEND / lock).read_text(encoding="utf-8")
    entries = re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", body, re.M)
    assert len(entries) > 20 and body.count("--hash=sha256:") >= len(entries)


@pytest.mark.parametrize("source, lock", [("requirements_api.txt", "requirements_api.lock"), ("requirements_media.txt", "requirements_media.lock")])
def test_every_direct_pin_is_in_the_lock_at_the_same_version(source, lock):
    locked = {name.lower().replace("_", "-"): version
              for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", (BACKEND / lock).read_text(encoding="utf-8"), re.M)}
    pins = re.findall(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([0-9A-Za-z.+!_-]+)", (BACKEND / source).read_text(encoding="utf-8"), re.M)
    assert pins
    for name, version in pins:
        assert locked.get(name.lower().replace("_", "-")) == version, f"{name}=={version} is not in {lock}; regenerate it"
