"""The API's view of the workload registry: core's descriptors plus the release data."""

import re
from pathlib import Path

import pytest

from cvf_core.domain import workloads as core_workloads
from cvf_core.domain.workloads import WorkloadDescriptor
from cvf_core.queue.messages import JobKind
from occiplab_api.compute import workloads
from occiplab_api.compute.workloads import BUNDLES_PATH

ROOT = Path(__file__).resolve().parents[2]


def test_every_job_kind_has_a_descriptor_and_every_descriptor_names_a_job_kind():
    loaded = core_workloads.load_workloads()
    assert set(loaded) == set(JobKind)
    for kind, descriptor in loaded.items():
        assert isinstance(descriptor, WorkloadDescriptor)
        assert descriptor.kind is kind
        # The API's view resolves the same declaration for every kind.
        assert workloads.descriptor(kind) is descriptor


def test_a_kind_without_machine_is_not_offloadable_and_the_other_way_around():
    for kind in (JobKind.MEDIA_PROBE, JobKind.QUALITY_RUN, JobKind.DATASET_PREPARE, JobKind.DATASET_EXPORT):
        assert workloads.offloadable(kind) is False
        assert workloads.descriptor(kind).targets == ("cloud",)
    for kind in (JobKind.TRACKING_RUN, JobKind.REANCHOR_RUN, JobKind.TRAINING_RUN):
        assert workloads.offloadable(kind) is True


def test_runtime_for_and_min_vram_mb_come_from_the_descriptor():
    assert workloads.runtime_for(JobKind.TRACKING_RUN) == "tracking"
    assert workloads.runtime_for(JobKind.TRAINING_RUN) == "training"
    assert workloads.runtime_for(JobKind.MEDIA_PROBE) == "media"
    tracking = core_workloads.descriptor(JobKind.TRACKING_RUN)
    assert workloads.min_vram_mb(JobKind.TRACKING_RUN) == tracking.resources.min_vram_mb
    assert workloads.min_vram_mb(JobKind.REANCHOR_RUN) == core_workloads.descriptor(
        JobKind.REANCHOR_RUN
    ).resources.min_vram_mb


def test_min_vram_mb_is_refused_for_a_kind_without_resources():
    with pytest.raises(ValueError, match="no resources"):
        workloads.min_vram_mb(JobKind.MEDIA_PROBE)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        workloads.descriptor("not.a.kind")
    with pytest.raises(ValueError):
        workloads.offloadable("not.a.kind")


def test_a_descriptor_with_an_unknown_field_is_rejected():
    text = core_workloads.WORKLOADS_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        core_workloads.parse_workloads(text.replace(
            "    runtime: tracking\n", "    runtime: tracking\n    bogus: 1\n", 1
        ))


def test_a_bad_vram_value_is_rejected():
    text = core_workloads.WORKLOADS_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="min_vram_mb"):
        core_workloads.parse_workloads(text.replace(
            "min_vram_mb: 6000               # per GPU", "min_vram_mb: -1", 1
        ))


def test_a_non_integer_priority_is_rejected():
    text = core_workloads.WORKLOADS_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="priority"):
        core_workloads.parse_workloads(text.replace(
            "priority: 1                       # started from Fix while the user waits",
            "priority: high",
            1,
        ))


def test_a_kind_without_machine_must_not_declare_machine_fields():
    text = core_workloads.WORKLOADS_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="must not declare"):
        core_workloads.parse_workloads(text.replace(
            "media.probe:     { runtime: media, targets: [cloud] }",
            "media.probe:     { runtime: media, targets: [cloud], priority: 5 }",
        ))


def test_bundles_and_images_load_and_validate(tmp_path, monkeypatch):
    bundles = tmp_path / "bundles.yaml"
    bundles.write_text(
        "bundles:\n"
        "  tracking: { version: \"1.0.0\", manifestSha256: \"abc123\", platforms: [win-x64, linux-x64] }\n"
        "  training: { version: \"1.0.0\", manifestSha256: \"def456\", platforms: [win-x64] }\n"
        "images:\n"
        "  tracking: registry.example/cvf-worker-tracking@sha256:0123\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(workloads, "BUNDLES_PATH", bundles)
    workloads._release_data.cache_clear()
    try:
        tracking = workloads.bundle_for("tracking")
        assert tracking is not None and tracking["version"] == "1.0.0"
        assert tracking["manifestSha256"] == "abc123"
        assert tracking["platforms"] == ["win-x64", "linux-x64"]
        assert workloads.bundle_for("training")["platforms"] == ["win-x64"]
        assert workloads.bundle_for("media") is None
        assert workloads.image_for("tracking") == "registry.example/cvf-worker-tracking@sha256:0123"
        assert workloads.image_for("training") is None
    finally:
        workloads._release_data.cache_clear()


def test_a_bundle_entry_missing_a_required_field_is_rejected(tmp_path, monkeypatch):
    bundles = tmp_path / "bundles.yaml"
    bundles.write_text(
        "bundles:\n"
        "  tracking: { version: \"1.0.0\", platforms: [win-x64] }\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(workloads, "BUNDLES_PATH", bundles)
    workloads._release_data.cache_clear()
    try:
        with pytest.raises(ValueError, match="manifestSha256"):
            workloads.bundle_for("tracking")
    finally:
        workloads._release_data.cache_clear()


def test_a_missing_bundles_file_means_no_release_published(monkeypatch):
    monkeypatch.setattr(workloads, "BUNDLES_PATH", BUNDLES_PATH.parent / "no-such-file.yaml")
    workloads._release_data.cache_clear()
    try:
        assert workloads.bundle_for("tracking") is None
        assert workloads.image_for("tracking") is None
    finally:
        workloads._release_data.cache_clear()


def test_no_compute_or_dispatch_module_names_a_specific_kind():
    """Placement and dispatch stay kind-generic: a new offloadable kind is a descriptor change, not a code change."""
    kind_strings = [kind.value for kind in JobKind]
    pattern = re.compile("|".join(re.escape(s) for s in kind_strings))
    offenders = []
    for folder in ("compute", "dispatch"):
        for path in sorted((ROOT / "occiplab_api" / folder).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{line_no}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
