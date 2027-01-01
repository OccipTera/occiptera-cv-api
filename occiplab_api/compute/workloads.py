"""The API's view of the workload registry.

The descriptors (where each workload may run, what it needs, what it may read
and write) live in core: the API, the worker repositories and the bundle build
must all read the same declaration. This module is the API's thin view over
them, plus the release data the bundle publish job writes to ``bundles.yaml``
beside it (which signed bundle version a runtime role uses).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from cvf_core.domain.workloads import WorkloadDescriptor, descriptor, offloadable
from cvf_core.queue.messages import JobKind

BUNDLES_PATH = Path(__file__).with_name("bundles.yaml")

# A bundle entry: the signed manifest a connector downloads for one runtime role.
Bundle = dict[str, object]


@lru_cache(maxsize=1)
def _release_data() -> tuple[dict[str, Bundle], dict[str, str]]:
    """The release data: role -> the signed manifest of its bundle, and role -> pinned image.

    Written by the bundle publish job, never by hand. An absent or empty file
    means no bundle has been published yet (a development checkout).
    """
    if not BUNDLES_PATH.exists():
        return {}, {}
    data = yaml.safe_load(BUNDLES_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("bundles.yaml: expected a mapping")

    bundles: dict[str, Bundle] = {}
    raw_bundles = data.get("bundles")
    if raw_bundles is not None:
        if not isinstance(raw_bundles, dict):
            raise ValueError("bundles.yaml: 'bundles' must be a mapping")
        for role, entry in raw_bundles.items():
            if not isinstance(entry, dict):
                raise ValueError(f"bundles.yaml: {role} must be a mapping")
            for name in ("version", "manifestSha256", "platforms"):
                if name not in entry:
                    raise ValueError(f"bundles.yaml: {role} is missing '{name}'")
            version, digest = entry["version"], entry["manifestSha256"]
            if not isinstance(version, str) or not version:
                raise ValueError(f"bundles.yaml: {role} 'version' must be a non-empty string")
            if not isinstance(digest, str) or not digest:
                raise ValueError(f"bundles.yaml: {role} 'manifestSha256' must be a non-empty string")
            platforms = entry["platforms"]
            if not isinstance(platforms, list) or not all(isinstance(p, str) and p for p in platforms):
                raise ValueError(f"bundles.yaml: {role} 'platforms' must be a list of non-empty strings")
            bundles[str(role)] = dict(entry)

    images: dict[str, str] = {}
    raw_images = data.get("images")
    if raw_images is not None:
        if not isinstance(raw_images, dict):
            raise ValueError("bundles.yaml: 'images' must be a mapping")
        for role, ref in raw_images.items():
            if not isinstance(ref, str) or not ref:
                raise ValueError(f"bundles.yaml: image {role} must be a non-empty reference")
            images[str(role)] = ref

    return bundles, images


def bundle_for(role: str) -> Bundle | None:
    """The signed manifest a connector downloads for a runtime role, or None when none is published."""
    return _release_data()[0].get(role)


def image_for(role: str) -> str | None:
    """The pinned Docker image reference for a runtime role, or None when the role runs natively only."""
    return _release_data()[1].get(role)


# Kinds that need a bundle newer than the first one: role and the first bundle version whose worker has the handler. A machine
# is told the published bundle version of each role it may run, so a published bundle below this one never gets the kind.
# The model export first works in training bundle 0.7.1. 0.7.0 carries the handler, but its sandboxed runner cannot import its libraries on a connector (#571), so a machine on 0.7.0 must not be offered the kind. It must equal the tag of the first release whose export runs on a machine.
MODEL_EXPORT_MIN_TRAINING_BUNDLE = "0.7.1"
# The model evaluation first works in the training bundle that carries its handler and predict runner (#562): 0.11.0. Bundle
# 0.10.0 and every earlier one has no handler, so a connector on them must not be offered the kind. This must stay above the
# latest published training bundle until the release that carries the handler is published (fail closed); it must equal the tag
# of that release.
MODEL_EVALUATE_MIN_TRAINING_BUNDLE = "0.11.0"
# Trying a model (#267) first works in the training bundle after 0.12.3, the one that carries its handler and the segmentation outlines
# of the predict runner. Until that bundle is published a machine is not offered the kind (fail closed); it must equal the tag of the
# release that carries the handler.
MODEL_PREDICT_MIN_TRAINING_BUNDLE = "0.13.0"
# A re-anchor run that starts a new object (one with no results yet) needs the tracking worker that can track it (#849). Older
# tracking bundles re-anchor only objects already in the dataset, so a machine on them must not be sent such a run. No bundle
# with the change exists yet: this is the first tag after 0.3.2 (bundle-v0.3.3) and must equal the tag of the release that carries
# the worker change. While the published tracking bundle is below it, such a run goes to the cloud only (fail closed).
REANCHOR_NEW_OBJECT_MIN_TRACKING_BUNDLE = "0.3.3"
KIND_MIN_BUNDLE: dict[JobKind, tuple[str, str]] = {
    JobKind.MODEL_EXPORT: ("training", MODEL_EXPORT_MIN_TRAINING_BUNDLE),
    JobKind.MODEL_EVALUATE: ("training", MODEL_EVALUATE_MIN_TRAINING_BUNDLE),
    JobKind.MODEL_PREDICT: ("training", MODEL_PREDICT_MIN_TRAINING_BUNDLE),
}


def bundle_supports(kind: JobKind | str) -> bool:
    """True when the published bundle of the kind's role is new enough to run it (no published bundle: False, fail closed)."""
    from occiplab_api.compute.service import version_below

    needed = KIND_MIN_BUNDLE.get(JobKind(kind))
    if needed is None:
        return True
    bundle = bundle_for(needed[0])
    return bundle is not None and not version_below(str(bundle["version"]), needed[1])


def bundle_supports_new_object_reanchor() -> bool:
    """True when the published tracking bundle has the worker change that re-anchors a new object (none published: False)."""
    from occiplab_api.compute.service import version_below

    bundle = bundle_for("tracking")
    return bundle is not None and not version_below(str(bundle["version"]), REANCHOR_NEW_OBJECT_MIN_TRACKING_BUNDLE)


def runtime_for(kind: JobKind | str) -> str:
    """The runtime role that runs the kind (which bundle or image it goes in)."""
    return descriptor(kind).runtime


def min_vram_mb(kind: JobKind | str) -> int:
    """The per-GPU VRAM a machine run of the kind needs (from the descriptor's resources)."""
    d = descriptor(kind)
    if d.resources is None:
        raise ValueError(f"{d.kind.value}: the descriptor declares no resources")
    return d.resources.min_vram_mb


__all__ = [
    "Bundle", "BUNDLES_PATH", "KIND_MIN_BUNDLE", "MODEL_EVALUATE_MIN_TRAINING_BUNDLE", "MODEL_EXPORT_MIN_TRAINING_BUNDLE", "MODEL_PREDICT_MIN_TRAINING_BUNDLE", "REANCHOR_NEW_OBJECT_MIN_TRACKING_BUNDLE", "bundle_for", "bundle_supports", "bundle_supports_new_object_reanchor", "descriptor", "image_for",
    "min_vram_mb", "offloadable", "runtime_for", "WorkloadDescriptor",
]
