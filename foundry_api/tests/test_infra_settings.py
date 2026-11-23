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
    probe = re.search(r"path: '([^']+)'", (REPO / "infra" / "modules" / "api-app.bicep").read_text(encoding="utf-8"))
    from foundry_api.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    paths |= {c.path for r in app.routes if hasattr(r, "effective_route_contexts") for c in r.effective_route_contexts()}
    assert probe and probe.group(1) in paths


# -- the worker jobs ------------------------------------------------------------------------------------------------

MAIN = (REPO / "infra" / "main.bicep").read_text(encoding="utf-8")
JOB = (REPO / "infra" / "modules" / "worker-job.bicep").read_text(encoding="utf-8")
STORAGE = (REPO / "infra" / "modules" / "storage.bicep").read_text(encoding="utf-8")


def _job_modules() -> dict[str, list[str]]:
    """Each worker job module in main.bicep with the queues it was given."""
    found = {}
    for match in re.finditer(r"module (\w+Job) 'modules/worker-job\.bicep'.*?\n}\n", MAIN, flags=re.S):
        queues = re.search(r"queueNames: \[([^\]]*)\]", match.group(0))
        found[match.group(1)] = re.findall(r"'([^']+)'", queues.group(1)) if queues else []
    return found


def test_all_three_workers_have_a_job_on_the_queues_the_dispatcher_uses():
    from foundry_api.dispatch.messages import QUEUE_FOR_KIND

    def queues_of(*kinds):
        return {QUEUE_FOR_KIND[kind] for kind in kinds}

    from foundry_api.dispatch.messages import JobKind

    jobs = _job_modules()
    assert set(jobs) == {"mediaJob", "trackingJob", "trainingJob"}
    wanted = {
        "mediaJob": queues_of(JobKind.MEDIA_PROBE, JobKind.QUALITY_RUN, JobKind.DATASET_PREPARE),
        "trackingJob": queues_of(JobKind.TRACKING_RUN, JobKind.REANCHOR_RUN),
        "trainingJob": queues_of(JobKind.TRAINING_RUN),
    }
    for name, queues in wanted.items():
        assert set(jobs[name]) == queues, f"{name} listens to {jobs[name]}, the dispatcher uses {sorted(queues)}"


def test_every_queue_a_job_listens_to_is_created_by_the_storage_template():
    created = set(re.findall(r"'(jobs-[a-z]+(?:-poison)?)'", STORAGE))
    for name, queues in _job_modules().items():
        assert set(queues) <= created, f"{name}: queues the storage template does not create"


def test_worker_job_variables_are_ones_the_workers_read():
    names = set(re.findall(r"\{ name: '([A-Z][A-Z0-9_]+)'", JOB))
    assert {"WORKER_MODE", "WORKER_QUEUES", "WORKER_API_URL", "WORKER_API_SCOPE", "AZURE_QUEUE_ACCOUNT_URL"} <= names
    unknown = sorted(names - _documented() - PLATFORM)
    assert not unknown, f"infra/modules/worker-job.bicep sets variables nothing reads: {unknown}"


def test_workers_use_their_identity_not_the_shared_secret():
    # No variable of that name is set on any container (comments may mention it).
    assert "{ name: 'WORKER_SHARED_SECRET'" not in MAIN and "{ name: 'WORKER_SHARED_SECRET'" not in JOB
    assert "WORKER_API_SCOPE" in JOB and "'.default'" not in JOB  # the scope is built from the API audience in main.bicep
    assert "/.default" in MAIN


def test_the_cloud_workers_need_no_tables_connection_and_one_message_per_run():
    assert "'AZURE_TABLE_AUTH_MODE', value: 'disabled'" in JOB
    assert "{ name: 'WORKER_MODE', value: 'single' }" in JOB
    assert "replicaRetryLimit: 0" in JOB  # the queue's own retry decides, so a crash cannot run a message twice


def test_the_api_gets_the_sign_in_settings_a_production_start_needs():
    names = set(_api_env_names())
    assert {"AUTH_ISSUERS", "AUTH_CLIENT_ID", "AUTH_API_AUDIENCE"} <= names


# -- no account keys, a budget -------------------------------------------------------------------------------------------


def test_no_container_is_given_a_storage_key_or_connection_string():
    infra = REPO / "infra"
    for path in [infra / "main.bicep", *sorted((infra / "modules").glob("*.bicep"))]:
        text = path.read_text(encoding="utf-8")
        names = set(re.findall(r"\{ name: '([A-Z][A-Z0-9_]+)'", text))
        keyish = {n for n in names if "CONNECTION_STRING" in n or n.endswith("_KEY")} - {"APPLICATIONINSIGHTS_CONNECTION_STRING"}
        assert not keyish, f"{path.name} gives a container a secret by name: {sorted(keyish)}"
        assert "allowSharedKeyAccess: true" not in text, f"{path.name} enables shared-key access on storage"


def test_storage_keys_are_never_read_by_the_templates():
    for path in (REPO / "infra").rglob("*.bicep"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"(\w+)\.listKeys\(", text):
            # The Container Apps environment needs its Log Analytics workspace key to send logs, and Redis here is key-authenticated
            # (its key goes to Key Vault); storage keys are never needed.
            assert match.group(1) in {"workspace", "redis"}, f"{path.name} reads keys from {match.group(1)}"


def test_the_budget_module_is_wired_and_off_by_default():
    assert "param budgetAmount int = 0" in MAIN
    assert "module budget 'modules/budget.bicep' = if (budgetAmount > 0" in MAIN
    budget = (REPO / "infra" / "modules" / "budget.bicep").read_text(encoding="utf-8")
    assert "thresholdType: 'Forecasted'" in budget and "threshold: 80" in budget


# -- findings from the infra review (Q16) --------------------------------------------------------------------------------


def test_the_redis_key_reaches_the_api_through_key_vault_never_as_plain_text():
    assert "{ name: 'REDIS_PASSWORD', secretRef: 'redis-key' }" in MAIN
    assert "REDIS_PASSWORD', value" not in MAIN
    assert "keyVaultUrl: keyvault.outputs.redisKeySecretUri" in MAIN
    redis = (REPO / "infra" / "modules" / "redis.bicep").read_text(encoding="utf-8")
    assert "@secure()\noutput primaryKey" in redis  # a secure output, not shown in deployment history
    vault = (REPO / "infra" / "modules" / "keyvault.bicep").read_text(encoding="utf-8")
    assert "@secure()" in vault and "Microsoft.KeyVault/vaults/secrets" in vault


def test_the_api_identity_can_read_key_vault_secrets():
    # The container resolves the secret with its own identity, so that identity needs the Key Vault Secrets User role.
    vault_call = MAIN[MAIN.index("module keyvault"):]
    vault_call = vault_call[: vault_call.index("\n}\n")]
    assert "identities.outputs.apiPrincipalId" in vault_call


def test_browser_uploads_do_not_depend_on_the_api_setting_cors_at_runtime():
    # With a managed identity the API cannot change the account's CORS; this rule is what the browser meets in the cloud.
    assert "allowedHeaders: ['*']" in STORAGE and "exposedHeaders: ['*']" in STORAGE
    assert "'PUT'" in STORAGE and "'GET'" in STORAGE


def test_a_slow_first_start_is_not_killed_by_the_liveness_probe():
    app = (REPO / "infra" / "modules" / "api-app.bicep").read_text(encoding="utf-8")
    assert "type: 'Startup'" in app and "type: 'Liveness'" in app


# -- Redis can be left out ------------------------------------------------------------------------------------------------


def test_redis_is_a_switch_and_dev_runs_without_it():
    assert "param enableRedis bool = true" in MAIN
    assert "module redis 'modules/redis.bicep' = if (enableRedis)" in MAIN
    dev = (REPO / "infra" / "parameters" / "dev.bicepparam").read_text(encoding="utf-8")
    prod = (REPO / "infra" / "parameters" / "prod.bicepparam").read_text(encoding="utf-8")
    assert "param enableRedis = false" in dev and "param enableRedis = true" in prod


def test_without_redis_the_api_has_no_cache_keeps_streams_in_memory_and_runs_one_replica():
    assert "{ name: 'CACHE_ENABLED', value: 'false' }" in MAIN
    assert "{ name: 'REALTIME_BACKEND', value: 'memory' }" in MAIN
    assert "maxReplicas: enableRedis ? 3 : 1" in MAIN
    assert "secrets: enableRedis ?" in MAIN  # no Key Vault secret reference without Redis
