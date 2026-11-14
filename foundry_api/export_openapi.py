"""Print the OpenAPI schema (for CI contract checks and client generation).

Usage: ``python -m foundry_api.export_openapi > openapi.json``
"""

from __future__ import annotations

import json
import os
import sys


def main() -> None:
    # The schema is built from route declarations only; no storage is touched,
    # but settings loading needs a connection string to exist.
    os.environ.setdefault("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true")
    os.environ.setdefault("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    from foundry_api.main import app

    json.dump(app.openapi(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
