"""Who may import whom inside the API (plan 12 §4 step 4).

A small, dependency-free stand-in for import-linter: it reads every production module's imports and fails when one crosses a
boundary. The rules keep the layers one-directional, so a storage module can never reach back up into a route, and no
production code can depend on test helpers (the container image does not contain tests).

If a rule fails, move the shared piece down to a lower layer. Shared code with the workers belongs in occiptera-cv-core.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER_SERVICES = ("media_worker", "tracking_worker", "training_worker")

# (who, may not import). Prefixes of dotted module names.
FORBIDDEN = [
    # Nothing in production depends on tests.
    (("foundry_api",), ("foundry_api.tests", "tests")),
    # Lower layers never reach up into the web layer or the app entry point.
    (("foundry_api.storage", "foundry_api.cache", "foundry_api.dispatch", "foundry_api.realtime", "foundry_api.services"),
     ("foundry_api.routes", "foundry_api.api", "foundry_api.main")),
    # Storage and cache plumbing know nothing about application services.
    (("foundry_api.storage", "foundry_api.cache"), ("foundry_api.services",)),
    # The application layer (commands) knows nothing about HTTP.
    (("foundry_api.application",), ("foundry_api.api", "foundry_api.routes", "foundry_api.main", "fastapi", "starlette")),
    # The API is a separate program from the workers: it never imports worker code.
    (("foundry_api",), WORKER_SERVICES),
]


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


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
    for path in (ROOT / "foundry_api").rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        yield path, _module_name(path)


def test_no_module_crosses_a_forbidden_boundary():
    violations = []
    for path, module in _production_modules():
        imports = _imports(path, module)
        for who, banned in FORBIDDEN:
            if not _under(module, who):
                continue
            for name in sorted(imports):
                if _under(name, banned):
                    violations.append(f"{module} imports {name}  (rule: {who[0]}... must not import {banned[0]}...)")
    assert not violations, "\n".join(sorted(set(violations)))


def test_the_rules_apply_to_real_modules():
    modules = {m for _, m in _production_modules()}
    assert "foundry_api.main" in modules and "foundry_api.storage.table_client" in modules
    # A rule that matches nothing would pass vacuously (the worker rule is about imports, so it needs no match).
    for who, _ in FORBIDDEN:
        assert any(_under(m, who) for m in modules), f"no module matches {who}"


def test_the_api_and_its_tests_never_import_a_worker_service():
    """The API repository has no worker code: its tests use stand-ins that follow the worker contract."""
    offenders = []
    for path in (ROOT / "foundry_api").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        module = _module_name(path)
        for name in _imports(path, module):
            if _under(name, WORKER_SERVICES):
                offenders.append(f"{module} imports {name}")
    assert not offenders, "\n".join(sorted(set(offenders)))
