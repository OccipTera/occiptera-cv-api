"""Generate ``docs/api.md`` from the public OpenAPI schema.

Usage: ``python -m occiplab_api.export_api_docs`` (CI fails when the committed
file is out of date, the same way it does for ``docs/configuration.md``).
"""

from __future__ import annotations

import sys
from pathlib import Path

from occiplab_api.export_openapi import build_schema

HEADER = """# OccipLab API (v1)

> Generated from the running app by `python -m occiplab_api.export_api_docs`. Do not edit by hand.
> The machine-readable contract is [`openapi.v1.json`](openapi.v1.json); in a running
> development server the interactive reference is at `/docs`.

## Conventions

- **Base path** `/api/v1`. JSON is camelCase. Timestamps are ISO 8601 UTC.
- **Errors** are `application/problem+json` (RFC 9457) with a stable `code` and a `traceId`.
- **Auth** is a bearer access token in the `Authorization` header, never in the URL. Someone
  else's resource and a missing one both return `404`.
- **Starting work** returns `202` with a `Location` for the run. Retrying with the same
  `Idempotency-Key` returns the run already started; reusing a key with a different body is `422`.
- **Changing a job** needs `If-Match` with the `ETag` from the last read (`428` when missing,
  `412` when stale).
- **Lists** return `nextCursor`; pass it back as `cursor` to continue.
- **Limits**: `429` when you have too many runs or uploads in progress.

"""

METHODS = ("get", "post", "put", "patch", "delete")


def render() -> str:
    schema = build_schema(public=True)
    by_tag: dict[str, list[tuple[str, str, dict]]] = {}
    for path, item in sorted(schema["paths"].items()):
        for method in METHODS:
            op = item.get(method)
            if op:
                by_tag.setdefault((op.get("tags") or ["Other"])[0], []).append((method.upper(), path, op))
    lines = [HEADER]
    for tag in sorted(by_tag):
        lines += [f"## {tag}", "", "| Method | Path | What it does | Operation id |", "|---|---|---|---|"]
        for method, path, op in by_tag[tag]:
            summary = (op.get("summary") or "").replace("|", "\\|")
            lines.append(f"| {method} | `{path}` | {summary} | `{op.get('operationId', '')}` |")
        lines.append("")
    lines += [
        "## Error codes",
        "",
        "Every error body has a `code` you can switch on. Codes not listed here are `http.<status>`",
        "(for example `http.404`), and `request.validation_failed` lists the offending fields in `errors`.",
        "",
        error_codes(),
        "",
    ]
    return "\n".join(lines)


def error_codes() -> str:
    from occiplab_api.api.problem import CODE_RULES

    seen: dict[str, tuple[int, str]] = {}
    for status, _phrase, code, meaning in CODE_RULES:
        seen.setdefault(code, (status, meaning))
    rows = ["| Code | HTTP | Meaning |", "|---|---|---|"]
    rows += [f"| `{code}` | {status} | {meaning} |" for code, (status, meaning) in sorted(seen.items())]
    return "\n".join(rows)


def main() -> None:
    docs = Path(__file__).resolve().parents[1] / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "api.md").write_text(render(), encoding="utf-8")
    import json

    (docs / "openapi.v1.json").write_text(
        json.dumps(build_schema(public=True), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    sys.stdout.write(f"Wrote {docs / 'api.md'} and {docs / 'openapi.v1.json'}\n")


if __name__ == "__main__":
    main()
