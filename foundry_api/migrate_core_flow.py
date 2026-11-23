"""Move jobs that existed before the draft, versions and datasets models onto them.

    python -m foundry_api.migrate_core_flow --dry-run          # report what would change, change nothing
    python -m foundry_api.migrate_core_flow                    # do it
    python -m foundry_api.migrate_core_flow --job 1001         # one job only

For every job:

* An object saved before per-object states has no state. It becomes ``tracked`` when the job's tracking finished (the dataset
  holds its results) and ``new`` otherwise, and the state is written to the row.
* A job that has a dataset and was reviewed to the end, or has a finished training run, gets an **imported v1** frozen from
  that dataset (no publish checklist; the build still applies the user's corrections and exclusions). Its training runs that
  have no version are pointed at it, so every model names the data it came from.

* Every version of the job belongs to a **dataset**: a dataset named after the video is created for the job (or the job's
  existing one is used) and its versions are linked to it, keeping their numbers.

Safe to run again: a job that already has a version, objects that already have a state, and versions that already
belong to a dataset are left alone.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJobStatus
from foundry_api.draft_state import TrackState


async def _dataset_exists(container, job_id: str) -> bool:
    found = await asyncio.to_thread(
        container.blob_client.list_blobs, container.settings.blob.dataset_container, keys.dataset_key(job_id, "labels/"),
    )
    return bool(found)


async def migrate_job(container, job_id: str, *, dry_run: bool) -> dict[str, Any]:
    """Migrate one job. Returns what was (or, in a dry run, would be) done."""
    report: dict[str, Any] = {"jobId": job_id, "objectsSet": {}, "importedVersion": None, "trainingRunsLinked": [], "dataset": None, "notes": []}
    jobs, objects_service = container.services["job"], container.services["objects"]
    job = await jobs.get_job(job_id)
    if job is None:
        report["notes"].append("job not found")
        return report

    # 1. object states
    rows = await asyncio.to_thread(container.object_repo.list, job_id)
    missing = [int(r["RowKey"]) for r in rows if not r.get("trackState")]
    if missing:
        has_dataset = await _dataset_exists(container, job_id)
        tracked = has_dataset and not job.draft and job.status == TrackingJobStatus.COMPLETED
        state = TrackState.TRACKED if tracked else TrackState.NEW
        report["objectsSet"] = {state.value: missing}
        if not dry_run:
            await objects_service.set_states(job_id, missing, state)

    # 2. imported v1
    versions = container.services["versions"]
    if not await versions.list(job_id) and await _dataset_exists(container, job_id):
        review = await asyncio.to_thread(container.review_repo.get, job_id)
        training = container.services["training"]
        runs = [r for r in await training.list_runs(job_ids={job_id}) if r["status"] == "COMPLETED"]
        if (review and review.get("completed")) or runs:
            why = "review finished" if review and review.get("completed") else "a model was trained"
            report["importedVersion"] = f"v1 ({why})"
            unlinked = [r["runId"] for r in await training.list_runs(job_ids={job_id}) if not r.get("versionId")]
            if dry_run:
                report["trainingRunsLinked"] = unlinked
            else:
                version = await versions.import_version(job_id)
                report["importedVersion"] = f"{version['name']} {version['state']}" + (f": {version['error']}" if version.get("error") else "")
                if version["state"] == "ready":
                    for run_id in unlinked:
                        training._runs[run_id]["versionId"] = version["versionId"]
                        await training._persist_run(run_id)
                        report["trainingRunsLinked"].append(run_id)

    # 3. every version belongs to a dataset
    legacy = [v for v in await versions.list(job_id) if not v.get("datasetId")]
    if legacy or (dry_run and report["importedVersion"]):
        count = len(legacy) + (1 if dry_run and report["importedVersion"] else 0)
        existing = await container.services["datasets"].for_job(job_id, int(job.user_id or 0))
        if dry_run:
            name = existing["name"] if existing else await container.services["datasets"].suggest_name(job.video_file, int(job.user_id or 0))
            report["dataset"] = f"{name} with {count} version(s)" + ("" if existing else " (new)")
        else:
            dataset = existing or await versions.resolve_dataset(job, None)
            from foundry_api.storage import entities

            for version in legacy:
                await asyncio.to_thread(
                    container.version_repo.upsert, entities.version_to_entity(job_id, {**version, "datasetId": dataset["datasetId"]}),
                )
            report["dataset"] = f"{dataset['name']} with {len(legacy)} version(s)"
    return report


async def migrate_all(container, *, dry_run: bool, only: str | None = None) -> list[dict[str, Any]]:
    jobs = await container.services["job"].list_jobs()
    reports = []
    for job in sorted(jobs, key=lambda j: j.job_id):
        if only is not None and job.job_id != only:
            continue
        reports.append(await migrate_job(container, job.job_id, dry_run=dry_run))
    return reports


def _summary(reports: list[dict[str, Any]], dry_run: bool) -> str:
    lines = ["DRY RUN: nothing was changed." if dry_run else "Migration done."]
    for r in reports:
        parts = []
        if r["objectsSet"]:
            parts += [f"{len(ids)} object(s) -> {state}" for state, ids in r["objectsSet"].items()]
        if r["importedVersion"]:
            parts.append(f"imported {r['importedVersion']}")
        if r["trainingRunsLinked"]:
            parts.append(f"{len(r['trainingRunsLinked'])} training run(s) linked")
        if r["dataset"]:
            parts.append(f"dataset {r['dataset']}")
        parts += r["notes"]
        lines.append(f"  job {r['jobId']}: " + ("; ".join(parts) if parts else "nothing to do"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Move existing jobs onto the draft and versions model.")
    parser.add_argument("--dry-run", action="store_true", help="report only; change nothing")
    parser.add_argument("--job", help="migrate only this job id")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    from foundry_api.config import load_settings
    from foundry_api.config.container import build_container

    container = build_container(load_settings())

    async def run() -> list[dict[str, Any]]:
        await container.services["job"].list_jobs()  # loads the working set
        return await migrate_all(container, dry_run=args.dry_run, only=args.job)

    reports = asyncio.run(run())
    print(json.dumps(reports, indent=2) if args.json else _summary(reports, args.dry_run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
