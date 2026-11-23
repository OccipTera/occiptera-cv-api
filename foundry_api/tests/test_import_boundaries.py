"""Who may import whom (plan 12 §4 step 4).

A small, dependency-free stand-in for import-linter: it reads every production module's
imports and fails when one crosses a boundary. The rules keep the layers one-directional,
so a storage module can never reach back up into a route, and no production code can
depend on test helpers (the container images do not contain tests).

If a rule fails, move the shared piece down to a lower layer. Add to ALLOWED_EXCEPTIONS
only with a reason, and delete the entry when the code is cleaned up.
"""

import ast
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
# (folder under backend/, dotted package name it is imported as)
PRODUCTION_ROOTS = (
    ("foundry_api", "foundry_api"),
    ("services/media_worker/media_worker", "media_worker"),
    ("services/tracking_worker/tracking_worker", "tracking_worker"),
    ("services/training_worker/training_worker", "training_worker"),
    ("packages/cvf_core/cvf_core", "cvf_core"),
)

WORKER_SERVICES = ("media_worker", "tracking_worker", "training_worker")

# (who, may not import). Prefixes of dotted module names.
FORBIDDEN = [
    # Nothing in production depends on tests.
    (("foundry_api", *WORKER_SERVICES, "cvf_core"), ("foundry_api.tests", "tests")),
    # Lower layers never reach up into the web layer or the app entry point.
    (("foundry_api.storage", "cvf_core.blob", "foundry_api.cache", "foundry_api.dispatch",
      "foundry_api.realtime", "foundry_api.services"),
     ("foundry_api.routes", "foundry_api.api", "foundry_api.main")),
    # Storage, blob and queue plumbing know nothing about application services.
    (("foundry_api.storage", "cvf_core.blob", "foundry_api.cache"), ("foundry_api.services",)),
    # Workers are separate programs: they use the shared core package and never import the API at all.
    (WORKER_SERVICES, ("foundry_api",)),
    # Worker services do not import each other (the tracking image has no Ultralytics, the training image no SAM 2).
    (("media_worker",), ("tracking_worker", "training_worker")),
    (("tracking_worker",), ("media_worker", "training_worker")),
    (("training_worker",), ("media_worker", "tracking_worker")),
    # The application layer (commands) knows nothing about HTTP.
    (("foundry_api.application",), ("foundry_api.api", "foundry_api.routes", "foundry_api.main", "fastapi", "starlette")),
    # The shared core package stands alone: it never imports the API or a worker.
    (("cvf_core",), ("foundry_api", *WORKER_SERVICES)),
]

# (importing module, imported prefix): temporary, each with a reason.
ALLOWED_EXCEPTIONS: set[tuple[str, str]] = set()


def _module_name(path: Path, folder: str, package: str) -> str:
    parts = list(path.relative_to(BACKEND / folder).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join([package, *parts])


def _imports(path: Path, module: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    package = module.split(".")[:-1] if path.name != "__init__.py" else module.split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            found.add(prefix)
            found.update(f"{prefix}.{alias.name}" for alias in node.names)
    return found


def _under(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _production_modules():
    for folder, package in PRODUCTION_ROOTS:
        for path in (BACKEND / folder).rglob("*.py"):
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            yield path, _module_name(path, folder, package)


def test_no_module_crosses_a_forbidden_boundary():
    violations = []
    for path, module in _production_modules():
        imports = _imports(path, module)
        for who, banned in FORBIDDEN:
            if not _under(module, who):
                continue
            for name in sorted(imports):
                if _under(name, banned) and (module, name) not in ALLOWED_EXCEPTIONS:
                    violations.append(f"{module} imports {name}  (rule: {who[0]}... must not import {banned[0]}...)")
    assert not violations, "\n".join(sorted(set(violations)))


def test_the_rules_apply_to_real_modules():
    modules = {m for _, m in _production_modules()}
    assert "cvf_core.blob.client" in modules and "cvf_core.worker.runner" in modules
    assert "tracking_worker.handlers.tracking" in modules
    # A rule that matches nothing would pass vacuously.
    for who, _ in FORBIDDEN:
        assert any(_under(m, who) for m in modules), f"no module matches {who}"


def test_the_api_and_its_tests_never_import_a_worker_service():
    """The API repository has no worker code: its tests use stand-ins that follow the worker contract."""
    offenders = []
    for path in (BACKEND / "foundry_api").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        module = _module_name(path, "foundry_api", "foundry_api")
        for name in _imports(path, module):
            if _under(name, WORKER_SERVICES):
                offenders.append(f"{module} imports {name}")
    assert not offenders, "\n".join(sorted(set(offenders)))
