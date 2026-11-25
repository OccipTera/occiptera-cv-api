# Project instructions: occiptera-cv-api

The CV Foundry API (FastAPI, Python 3.12): public routes under `/api/v1`, worker-only routes under
`/internal/v1`, dispatch and reconciler for background runs, and the SSE event streams. State is in Azure
Tables, files in Blob Storage, work in Storage Queues, live logs and progress in Redis.

## Commands
- Install: `pip install -r requirements_dev.txt` (installs the code and the pinned `occiptera-cv-core` release).
  To read the private core repository, set `git config --global url."https://x-access-token:<token>@github.com/".insteadOf "https://github.com/"`
  with a token that can read it, or install a local checkout instead: `pip install -e ../occiptera-cv-core`.
- Tests: `python -m pytest -q` (uses in-memory fakes; the integration tests skip themselves unless Azurite is running, which the workspace's `dev/compose.yaml` starts).
- Defect lint (what CI runs): `ruff check --select E9,F63,F7,F82 .`
- Type check: `python -m mypy foundry_api --exclude tests --ignore-missing-imports`
- Build the image: `docker build -t cvf-api .`

## Rules
1. Confirm every path, route, field and function with a search before using it. Never invent any of them.
2. Public routes only under `/api/v1`; errors are problem+json; another user's job is a 404, never a 403.
3. Never read `os.environ` outside `foundry_api/config/`.
4. The generated files (`docs/api.md`, `docs/openapi.v1.json`, `docs/configuration.md`) are rebuilt by CI;
   regenerate them after a route or tunable change, do not edit them by hand.
5. Never put secrets or machine-specific paths in committed files. Never read or edit `.env`.
6. Commit messages never mention an AI tool and carry no `Co-Authored-By` trailer. Do not push, and do not touch `development` or `main`; you work only on `qwen/lane-1`.
