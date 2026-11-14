"""The settings the Bicep template gives the API are ones the API actually reads.

A misspelt or renamed variable fails silently in the cloud: the API falls back to a
local default and then cannot reach anything. Catch it here instead.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "backend"
# Set for the platform's own tooling, not read by the API's configuration.
PLATFORM = {"APPLICATIONINSIGHTS_CONNECTION_STRING", "AZURE_CLIENT_ID"}


def _documented() -> set[str]:
    text = (BACKEND / ".env.example").read_text(encoding="utf-8")
    return set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M))


def _api_env_names() -> list[str]:
    bicep = (REPO / "infra" / "main.bicep").read_text(encoding="utf-8")
    block = bicep[bicep.index("module api"):]
    block = block[block.index("env: ["):]
    block = block[: block.index("\n    ]")]
    return re.findall(r"\{ name: '([A-Z][A-Z0-9_]+)'", block)


def test_every_variable_the_template_sets_is_one_the_api_reads():
    names = _api_env_names()
    assert len(names) >= 10
    unknown = sorted(set(names) - _documented() - PLATFORM)
    assert not unknown, f"infra/main.bicep sets variables the API does not read: {unknown}"


def test_the_template_sets_what_a_production_start_needs():
    names = set(_api_env_names())
    needed = {"AZURE_TABLE_ACCOUNT_URL", "AZURE_BLOB_ACCOUNT_URL", "AZURE_QUEUE_ACCOUNT_URL", "AUTH_MODE",
              "AUTH_REQUIRE_PRODUCTION", "CORS_ORIGINS", "API_DOCS_ENABLED"}
    assert not needed - names, f"missing from infra/main.bicep: {sorted(needed - names)}"


def test_the_container_health_probe_uses_a_route_that_exists():
    probe = re.search(r"path: '([^']+)'", (REPO / "infra" / "modules" / "api-app.bicep").read_text(encoding="utf-8"))
    from foundry_api.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    paths |= {c.path for r in app.routes if hasattr(r, "effective_route_contexts") for c in r.effective_route_contexts()}
    assert probe and probe.group(1) in paths
