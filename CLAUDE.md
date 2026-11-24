# Instructions for AI assistants working in this repository

This repository is `occiptera-cv-api`, the CV Foundry API. It is one of several repositories; the
workspace repository (`occiptera-cv-workspace`) holds the cross-repository rules and agent configuration.
When you are working from the workspace, its `CLAUDE.md` applies first.

## Commits
- Plain sentences: what changed and why. Do not mention Claude, Anthropic or any AI tool, and add no `Co-Authored-By` trailer.
- Never push unless the owner says so for that action.

## Rules for this repository
- Public routes live only under `/api/v1`; the worker-only surface is `/internal/v1`.
- Errors are `application/problem+json` (RFC 9457) with a stable `code` and a `traceId`.
- Every job and run route checks ownership; a resource that is missing or belongs to another user is a 404, never a 403.
- Never read `os.environ` outside `foundry_api/config/` (a test checks it).
- `docs/api.md`, `docs/openapi.v1.json` and `docs/configuration.md` are generated; regenerate them, do not edit them.
- A change to a queue message or to the `/internal/v1` worker bodies is additive; the shared code lives in the core package.

See `QWEN.md` for the commands.
