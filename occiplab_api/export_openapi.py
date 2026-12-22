"""Print the OpenAPI schema (for CI contract checks and client generation).

Usage::

    python -m occiplab_api.export_openapi            # everything the app serves
    python -m occiplab_api.export_openapi --public   # only the supported v1 surface
    python -m occiplab_api.export_api_docs           # docs/api.md from the public schema

``--public`` keeps ``/api/v1`` and ``/health`` operations (the contract clients
are generated from) and drops the legacy routes and the worker-only API.
"""

from __future__ import annotations

import json
import os
import sys

PUBLIC_PREFIXES = ("/api/v1/", "/health/")


def public_schema(schema: dict) -> dict:
    """The schema restricted to the supported v1 surface, with unused models pruned."""
    kept = {p: item for p, item in schema["paths"].items() if p.startswith(PUBLIC_PREFIXES)}
    trimmed = {**schema, "paths": kept}
    components = schema.get("components", {}).get("schemas", {})
    used: set[str] = set()

    def visit(node) -> None:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[1]
                if name not in used:
                    used.add(name)
                    visit(components.get(name, {}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(kept)
    trimmed["components"] = {
        **schema.get("components", {}),
        "schemas": {name: components[name] for name in sorted(used) if name in components},
    }
    used_tags = {t for item in kept.values() for op in item.values() for t in op.get("tags", [])}
    if "tags" in trimmed:
        trimmed["tags"] = [t for t in trimmed["tags"] if t.get("name") in used_tags]
    return trimmed


def build_schema(public: bool = False) -> dict:
    # The schema is built from route declarations only; no storage is touched,
    # but settings loading needs a connection string to exist.
    os.environ.setdefault("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true")
    os.environ.setdefault("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    from occiplab_api.main import app

    schema = app.openapi()
    return public_schema(schema) if public else schema


def main() -> None:
    json.dump(build_schema("--public" in sys.argv[1:]), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
