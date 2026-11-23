"""The deploy workflow only runs when asked, signs in without a stored secret, and uses files and names that exist."""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
TEXT = (REPO / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
TRIGGERS = WORKFLOW.get("on") or WORKFLOW.get(True)  # YAML reads a bare `on` as the boolean True


def test_it_runs_on_a_push_to_development_or_when_started_by_hand_and_never_on_other_branches():
    assert set(TRIGGERS) == {"push", "workflow_dispatch"}
    assert TRIGGERS["push"]["branches"] == ["development"]


def test_it_runs_the_same_checks_as_a_pull_request_before_deploying():
    assert WORKFLOW["jobs"]["ci"]["uses"] == "./.github/workflows/ci.yml"
    assert WORKFLOW["jobs"]["infra"]["needs"] == "ci"


def test_it_signs_in_with_a_short_lived_token_not_a_stored_secret():
    assert WORKFLOW["permissions"]["id-token"] == "write"
    assert "client-secret" not in TEXT and "creds:" not in TEXT
    for needed in ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_SUBSCRIPTION_ID", "AZURE_RESOURCE_GROUP"):
        assert f"vars.{needed}" in TEXT
    assert "secrets." not in TEXT  # the static web app's token is read from Azure at run time and masked


def test_every_job_belongs_to_the_chosen_environment_so_prod_can_require_approval():
    for name, job in WORKFLOW["jobs"].items():
        if "uses" in job:  # the CI call deploys nothing, so it needs no environment
            continue
        # A push to development has no input, so it means dev.
        assert job.get("environment") == "${{ inputs.environment || 'dev' }}", name


def test_the_files_it_builds_and_runs_exist():
    for dockerfile in re.findall(r"dockerfile: (Dockerfile\.\w+)", TEXT):
        assert (REPO / "backend" / dockerfile).is_file(), dockerfile
    assert (REPO / "infra" / "main.bicep").is_file()
    for env in ("dev", "prod"):
        assert (REPO / "infra" / "parameters" / f"{env}.bicepparam").is_file()
    assert (REPO / "web" / "scripts" / "apply-csp.mjs").is_file()


def test_the_images_it_passes_are_the_ones_the_parameter_files_read():
    wanted = set(re.findall(r"^\s+([A-Z]+_IMAGE):", TEXT, re.M))
    assert wanted == {"API_IMAGE", "MEDIA_IMAGE", "TRACKING_IMAGE", "TRAINING_IMAGE"}
    for env in ("dev", "prod"):
        params = (REPO / "infra" / "parameters" / f"{env}.bicepparam").read_text(encoding="utf-8")
        assert set(re.findall(r"readEnvironmentVariable\('([A-Z_]+)'", params)) == wanted


def test_the_outputs_it_reads_exist_in_the_template():
    main = (REPO / "infra" / "main.bicep").read_text(encoding="utf-8")
    for name in ("registryLoginServer", "apiUrl", "storageAccount", "spaHostname"):
        assert f"output {name} " in main, name
        assert name in TEXT


def test_the_image_names_match_what_ci_builds_and_the_template_expects():
    names = set(re.findall(r"name: (worker-\w+|api)\b", TEXT))
    assert names == {"api", "worker-media", "worker-tracking", "worker-training"}
