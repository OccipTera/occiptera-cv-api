"""The API image build files agree with the code they package (plan 10)."""

import re
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]


def _dockerfile() -> Path:
    # The repository root in both layouts: the monorepo's backend/Dockerfile.api and the API repository's Dockerfile.
    return BACKEND / "Dockerfile" if (BACKEND / "Dockerfile").is_file() else BACKEND / "Dockerfile.api"


def test_the_api_image_runs_as_an_unprivileged_user():
    text = _dockerfile().read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", "the API Dockerfile must end as a non-root user"


def test_the_api_image_installs_only_hashed_exact_versions():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "pip install --require-hashes --no-deps -r /tmp/requirements_api.lock" in text
    body = (BACKEND / "requirements_api.lock").read_text(encoding="utf-8")
    entries = re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", body, re.M)
    assert len(entries) > 20 and body.count("--hash=sha256:") >= len(entries)


def test_every_direct_pin_is_in_the_lock_at_the_same_version():
    locked = {name.lower().replace("_", "-"): version
              for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", (BACKEND / "requirements_api.lock").read_text(encoding="utf-8"), re.M)}
    pins = re.findall(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([0-9A-Za-z.+!_-]+)", (BACKEND / "requirements_api.txt").read_text(encoding="utf-8"), re.M)
    assert pins
    for name, version in pins:
        assert locked.get(name.lower().replace("_", "-")) == version, f"{name}=={version} is not in requirements_api.lock; regenerate it"
