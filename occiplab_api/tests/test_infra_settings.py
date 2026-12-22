"""The settings the Bicep template gives the API are ones the API actually reads.

A misspelt or renamed variable fails silently in the cloud: the API falls back to a
local default and then cannot reach anything. Catch it here instead.
"""

import os
import re
from pathlib import Path

import pytest

REPO = next(p for p in Path(__file__).resolve().parents if (p / "docs" / "openapi.v1.json").is_file())
# The infrastructure checkout: the monorepo's infra/ folder, or another checkout pointed at by INFRA_DIR.
INFRA = Path(os.environ["INFRA_DIR"]) if os.environ.get("INFRA_DIR") else REPO / "infra"
# Set for the platform's own tooling, not read by the API's configuration.
PLATFORM = {"APPLICATIONINSIGHTS_CONNECTION_STRING", "AZURE_CLIENT_ID"}


def _infra_available() -> bool:
    return (INFRA / "main.bicep").is_file()


def _skip_if_no_infra():
    if not _infra_available():
        pytest.skip("INFRA_DIR is not set and there is no infra folder")


def _read_infra(*parts: str) -> str:
    _skip_if_no_infra()
    return (INFRA / Path(*parts)).read_text(encoding="utf-8")


def _env_example() -> Path:
    return REPO / "backend" / ".env.example" if (REPO / "backend" / ".env.example").is_file() else REPO / ".env.example"


def _documented() -> set[str]:
    text = _env_example().read_text(encoding="utf-8")
    return set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M))


def _api_env_names() -> list[str]:
    bicep = _read_infra("main.bicep")
    block = bicep[bicep.index("module api"):]
    block = block[block.index("env: "):]
    block = block[: block.index("\n}\n")]  # the whole module: both the Redis and the no-Redis settings count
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
    probe = re.search(r"path: '([^']+)'", _read_infra("modules", "api-app.bicep"))
    from occiplab_api.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    paths |= {c.path for r in app.routes if hasattr(r, "effective_route_contexts") for c in r.effective_route_contexts()}
    assert probe and probe.group(1) in paths


# -- the worker jobs ------------------------------------------------------------------------------------------------

def _job_modules() -> dict[str, list[str]]:
    """Each worker job module in main.bicep with the queues it was given."""
    main = _read_infra("main.bicep")
    found = {}
    for match in re.finditer(r"module (\w+Job) 'modules/worker-job\.bicep'.*?\n}\n", main, flags=re.S):
        queues = re.search(r"queueNames: \[([^\]]*)\]", match.group(0))
        found[match.group(1)] = re.findall(r"'([^']+)'", queues.group(1)) if queues else []
    return found


def test_all_four_worker_jobs_are_on_the_queues_the_dispatcher_uses():
    from cvf_core.queue.messages import QUEUE_FOR_KIND

    def queues_of(*kinds):
        return {QUEUE_FOR_KIND[kind] for kind in kinds}

    from cvf_core.queue.messages import JobKind

    jobs = _job_modules()
    assert set(jobs) == {"mediaJob", "trackingJob", "trainingJob", "playbackJob"}
    wanted = {
        "mediaJob": queues_of(JobKind.MEDIA_PROBE, JobKind.QUALITY_RUN, JobKind.DATASET_PREPARE),
        "playbackJob": queues_of(JobKind.MEDIA_PLAYBACK),
        "trackingJob": queues_of(JobKind.TRACKING_RUN, JobKind.REANCHOR_RUN),
        "trainingJob": queues_of(JobKind.TRAINING_RUN),
    }
    for name, queues in wanted.items():
        assert set(jobs[name]) == queues, f"{name} listens to {jobs[name]}, the dispatcher uses {sorted(queues)}"


def test_every_queue_a_job_listens_to_is_created_by_the_storage_template():
    created = set(re.findall(r"'(jobs-[a-z]+(?:-poison)?)'", _read_infra("modules", "storage.bicep")))
    for name, queues in _job_modules().items():
        assert set(queues) <= created, f"{name}: queues the storage template does not create"


def test_worker_job_variables_are_ones_the_workers_read():
    names = set(re.findall(r"\{ name: '([A-Z][A-Z0-9_]+)'", _read_infra("modules", "worker-job.bicep")))
    assert {"WORKER_MODE", "WORKER_QUEUES", "WORKER_API_URL", "WORKER_API_SCOPE", "AZURE_QUEUE_ACCOUNT_URL"} <= names
    unknown = sorted(names - _documented() - PLATFORM)
    assert not unknown, f"infra/modules/worker-job.bicep sets variables nothing reads: {unknown}"


def test_workers_use_their_identity_not_the_shared_secret():
    main, job = _read_infra("main.bicep"), _read_infra("modules", "worker-job.bicep")
    # No variable of that name is set on any container (comments may mention it).
    assert "{ name: 'WORKER_SHARED_SECRET'" not in main and "{ name: 'WORKER_SHARED_SECRET'" not in job
    assert "WORKER_API_SCOPE" in job and "'.default'" not in job  # the scope is built from the API audience in main.bicep
    assert "/.default" in main


def test_the_cloud_workers_need_no_tables_connection_and_one_message_per_run():
    job = _read_infra("modules", "worker-job.bicep")
    assert "'AZURE_TABLE_AUTH_MODE', value: 'disabled'" in job
    assert "{ name: 'WORKER_MODE', value: 'single' }" in job
    assert "replicaRetryLimit: 0" in job  # the queue's own retry decides, so a crash cannot run a message twice


def test_the_api_gets_the_sign_in_settings_a_production_start_needs():
    names = set(_api_env_names())
    assert {"AUTH_ISSUERS", "AUTH_CLIENT_ID", "AUTH_API_AUDIENCE"} <= names


# -- no account keys, a budget -------------------------------------------------------------------------------------------


def test_no_container_is_given_a_storage_key_or_connection_string():
    for path in [INFRA / "main.bicep", *sorted((INFRA / "modules").glob("*.bicep"))]:
        _skip_if_no_infra()
        text = path.read_text(encoding="utf-8")
        # Only entries that carry a value in the template itself: one that points at a Key Vault secret (secretRef) is how a
        # key is supposed to reach a container.
        names = set(re.findall(r"\{ name: '([A-Z][A-Z0-9_]+)', value:", text))
        keyish = {n for n in names if "CONNECTION_STRING" in n or n.endswith("_KEY")} - {"APPLICATIONINSIGHTS_CONNECTION_STRING"}
        assert not keyish, f"{path.name} gives a container a secret by name: {sorted(keyish)}"
        assert "allowSharedKeyAccess: true" not in text, f"{path.name} enables shared-key access on storage"


def test_storage_keys_are_never_read_by_the_templates():
    _skip_if_no_infra()
    for path in INFRA.rglob("*.bicep"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"(\w+)\.listKeys\(", text):
            # The Container Apps environment needs its Log Analytics workspace key to send logs, and Redis here is key-authenticated
            # (its key goes to Key Vault); storage keys are never needed.
            assert match.group(1) in {"workspace", "redis"}, f"{path.name} reads keys from {match.group(1)}"


def test_the_budget_module_is_wired_and_off_by_default():
    main = _read_infra("main.bicep")
    assert "param budgetAmount int = 0" in main
    assert "module budget 'modules/budget.bicep' = if (budgetAmount > 0" in main
    budget = _read_infra("modules", "budget.bicep")
    assert "thresholdType: 'Forecasted'" in budget and "threshold: 80" in budget


# -- findings from the infra review (Q16) --------------------------------------------------------------------------------


def test_the_redis_key_reaches_the_api_through_key_vault_never_as_plain_text():
    main = _read_infra("main.bicep")
    assert "{ name: 'REDIS_PASSWORD', secretRef: 'redis-key' }" in main
    assert "REDIS_PASSWORD', value" not in main
    assert "keyVaultUrl: keyvault.outputs.redisKeySecretUri" in main
    redis = _read_infra("modules", "redis.bicep")
    assert "@secure()\noutput primaryKey" in redis  # a secure output, not shown in deployment history
    vault = _read_infra("modules", "keyvault.bicep")
    assert "@secure()" in vault and "Microsoft.KeyVault/vaults/secrets" in vault


def test_the_api_identity_can_read_key_vault_secrets():
    # The container resolves the secret with its own identity, so that identity needs the Key Vault Secrets User role.
    main = _read_infra("main.bicep")
    vault_call = main[main.index("module keyvault"):]
    vault_call = vault_call[: vault_call.index("\n}\n")]
    assert "identities.outputs.apiPrincipalId" in vault_call


def test_browser_uploads_do_not_depend_on_the_api_setting_cors_at_runtime():
    # With a managed identity the API cannot change the account's CORS; this rule is what the browser meets in the cloud.
    storage = _read_infra("modules", "storage.bicep")
    assert "allowedHeaders: ['*']" in storage and "exposedHeaders: ['*']" in storage
    assert "'PUT'" in storage and "'GET'" in storage


def test_a_slow_first_start_is_not_killed_by_the_liveness_probe():
    app = _read_infra("modules", "api-app.bicep")
    assert "type: 'Startup'" in app and "type: 'Liveness'" in app


# -- Redis can be left out ------------------------------------------------------------------------------------------------


def test_redis_is_a_switch_and_dev_runs_without_it():
    main = _read_infra("main.bicep")
    assert "param enableRedis bool = true" in main
    assert "module redis 'modules/redis.bicep' = if (enableRedis)" in main
    dev = _read_infra("parameters", "dev.bicepparam")
    prod = _read_infra("parameters", "prod.bicepparam")
    assert "param enableRedis = false" in dev and "param enableRedis = true" in prod


def test_without_redis_the_api_has_no_cache_keeps_streams_in_memory_and_runs_one_replica():
    main = _read_infra("main.bicep")
    assert "{ name: 'CACHE_ENABLED', value: 'false' }" in main
    assert "{ name: 'REALTIME_BACKEND', value: 'memory' }" in main
    assert "maxReplicas: enableRedis ? 3 : 1" in main
    # No Key Vault secret reference for Redis without Redis (the list may also carry the machines' secret).
    assert "secrets: enableRedis ?" in main or "secrets: concat(enableRedis ?" in main


def test_machines_are_off_by_default_and_their_signing_key_comes_from_the_deploy_secret():
    main = _read_infra("main.bicep")
    if "enableMachines" not in main:
        pytest.skip("this infrastructure checkout predates machines")
    assert "param enableMachines bool = false" in main
    assert "{ name: 'COMPUTE_MACHINES_ENABLED', value: 'true' }" in main
    assert "{ name: 'RUN_TOKEN_SIGNING_KEY', secretRef: 'run-token-key' }" in main
    assert "{ name: 'RUN_TOKEN_SIGNING_KEY', value:" not in main
    # Dev has machines on (the hosted environment the connector is tested against); prod stays off until it is released.
    for env, state in (("dev", "true"), ("prod", "false")):
        params = _read_infra(f"parameters/{env}.bicepparam")
        assert f"param enableMachines = {state}" in params
        assert "readEnvironmentVariable('RUN_TOKEN_SIGNING_KEY', '')" in params


# -- the settings store and the API's own defaults ----------------------------------------------------------------------


def test_the_stores_api_label_overrides_every_default_of_the_apis_settings_file():
    """A default made for a bare machine (Azurite, no sign-in) must not survive in the deployed environment: the store's api set
    names every key of occiplab_api/appsettings.json, except the Redis address, which only matters when the cache is on."""
    import json

    main = _read_infra("main.bicep")
    block = main[main.index("var appConfigApi"): main.index("var appConfigWorker")]
    store_keys = set(re.findall(r"^\s+([A-Z][A-Z0-9_]+):", block, flags=re.M))
    defaults = json.loads((REPO / "occiplab_api" / "appsettings.json").read_text(encoding="utf-8"))["settings"]
    leaking = sorted(set(defaults) - store_keys - {"REDIS_HOST", "REDIS_PORT"})
    assert not leaking, f"main.bicep's appConfigApi must set (or clear) these defaults of appsettings.json: {leaking}"
