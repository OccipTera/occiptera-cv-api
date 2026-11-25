# Instructions for AI assistants working in this repository

This repository is `occiptera-cv-api`, the CV Foundry API. It is one of several repositories; the
workspace repository (`occiptera-cv-workspace`) holds the cross-repository rules and agent configuration.
When you are working from the workspace, its `CLAUDE.md` applies first.

## Commits
- Plain sentences: what changed and why. Do not mention Claude, Anthropic or any AI tool, and add no `Co-Authored-By` trailer.
- Never commit or push to `development` or `main`, and never force-push. Every change gets its own branch cut from `origin/development` (`feat/`, `fix/`, `chore/` or `docs/`); push that branch and open a pull request.
- Never approve or merge a pull request and never enable auto-merge: the owner reviews and merges. The workspace `CLAUDE.md` ("Branches and pull requests") has the full rules.

## Rules for this repository
- Public routes live only under `/api/v1`; the worker-only surface is `/internal/v1`.
- Errors are `application/problem+json` (RFC 9457) with a stable `code` and a `traceId`.
- Every job and run route checks ownership; a resource that is missing or belongs to another user is a 404, never a 403.
- Never read `os.environ` outside `foundry_api/config/` (a test checks it).
- `docs/api.md`, `docs/openapi.v1.json` and `docs/configuration.md` are generated; regenerate them, do not edit them.
- A change to a queue message or to the `/internal/v1` worker bodies is additive; the shared code lives in the core package.

See `QWEN.md` for the commands.
