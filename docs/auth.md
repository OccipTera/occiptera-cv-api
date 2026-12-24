# Authentication and authorisation

How the API decides who is calling and what they may touch. Settings live in
`backend/.env.example` (the **Token validation** and **AUTH_*** sections) and in
[`configuration.md`](configuration.md).

## Modes

| `AUTH_MODE` | Meaning |
|---|---|
| `disabled` | Local development only. Every request is the fixed local user (`AUTH_DEV_USER`). The API logs a warning at start. |
| `oidc` | The browser signs in with OpenID Connect (authorisation code + PKCE) and sends a bearer token. The API validates it against the issuer's signing keys. |

`AUTH_REQUIRE_PRODUCTION=true` makes the API refuse to start with auth off, with
interactive docs on, and without a `VIDEO_TICKET_SECRET` of at least 32 bytes (it
signs the video playback tickets). Set it in every deployed environment.

## What a token must satisfy (oidc)

- Signed by one of the issuer's published keys (RS256). Keys are fetched once and
  cached; an unknown key id causes at most one refetch per
  `AUTH_JWKS_MIN_REFRESH_SECONDS` (default 300), so a flood of forged key ids cannot
  hammer the identity provider.
- Issuer is in `AUTH_ISSUERS`; audience is `AUTH_API_AUDIENCE` (or the client id). Set `AUTH_API_AUDIENCE` to the API app's
  Application ID URI, normally `api://<API app id>`: the browser's scope is built from it, and for that form the API also
  accepts the bare app id, which is what Entra version 2.0 access tokens carry as `aud`. The API app registration must issue
  version 2.0 tokens (`requestedAccessTokenVersion: 2`), because the issuer checked is the `/v2.0` one.
- Not expired, with `AUTH_CLOCK_SKEW_SECONDS` of leeway (default 60).
- Carries the `AUTH_REQUIRED_SCOPE` (default `access_as_user`) when it is an access token.

**ID tokens:** the browser app signs in through MSAL and sends an access token, so ID tokens
are rejected with 401 by default (`AUTH_ACCEPT_ID_TOKEN=false`). Set it to `true` only to keep
an older client working.

## Who may touch what

- Every `/api/v1` route needs a signed-in user.
- A route with `{job_id}` in its path carries the `require_job_access` dependency, and a
  training-run route carries `require_run_access`. Both return **404** — not 403 — when
  the job or run is missing *or* belongs to someone else, so ids cannot be probed.
- `backend/occiplab_api/tests/test_route_authorisation.py` walks the route table and
  fails if a new `/api/v1` route lacks the right dependency. Add the dependency to the
  router or route; do not rely on the handler remembering.
- Workers authenticate to `/internal/v1/worker` in one of two ways. Locally, with `WORKER_SHARED_SECRET` (at least 32
  random bytes). In the cloud, with an Entra app token from their managed identity that carries the `Worker` app role:
  leave `WORKER_SHARED_SECRET` unset on the API and the workers and set `WORKER_API_SCOPE` (for example
  `api://<api app id>/.default`) on the workers. A person's token never passes (it has no `Worker` role), and the secret stops
  working the moment it is unset. Workers never see user tokens.

## Hardening already in place

- Security headers on every response; request-body size cap; per-user (else per-IP)
  rate limits on reads and writes (`RATE_LIMIT_*`); video reads made with a playback ticket have
  their own limit per user (`RATE_LIMIT_VIDEO_PER_MINUTE`).
- CORS limited to `CORS_ORIGINS` with an explicit list of methods and headers.
- Interactive docs off unless `API_DOCS_ENABLED` (default on only with auth disabled).
- `last_login` is written at most once per hour per user; resolved users are cached for
  `AUTH_USER_CACHE_TTL_SECONDS`, so a suspension takes effect within that time.
- Tokens never travel in a URL. Live updates use `fetch` streaming with the header.

## Audit events

Sensitive actions write one structured line each on the `occiplab.audit` logger, carrying opaque
ids only (internal user id, job id, video id, a reason code), never names, e-mail addresses,
tokens or file names. Route that logger to its own sink in production.

| Event | When |
|---|---|
| `auth.signup` | A first sign-in created the account |
| `auth.signin` | A returning user, at most once per hour (the same throttle as the last-login write) |
| `auth.suspended` | A suspended account used the API |
| `access.denied` | A job the caller does not own, or that does not exist (`found` says which) |
| `job.deleted` | A job and its data were deleted |
| `upload.rejected` | A video failed the media check (`reason` is the stable code) |

## Content-Security-Policy

The policy names the API and the storage account, which differ per environment, so it is added
to the built site config at deploy time instead of being kept in `web/public/`:

```
cd web && npm run build
API_ORIGIN=https://api.example.com STORAGE_ORIGIN=https://<account>.blob.core.windows.net   node scripts/apply-csp.mjs
```

It allows scripts only from the site itself, connections to the API, storage and the sign-in
authority (`AUTHORITY_ORIGIN`, default `https://login.microsoftonline.com`), videos and images
from storage, and forbids framing and plugins. The script fails when an origin is missing or not
https. Inline styles are allowed because React sets style attributes.

## Not done yet

- Entra app registrations: `infra/entra/entra_setup.py` creates them (API app with `access_as_user` and the `Worker` role, SPA app)
  through Microsoft Graph; it has not been run against a real tenant, so read its `--dry-run` output first.
- One shared auth package for all services (the API now uses `cvf_core.auth` for
  token checks and `occiplab_api/auth` for the rest; merging them is cosmetic).
- The CSP has not been checked in a browser against the deployed site, and the Observatory
  scan from the plan's acceptance list has not been run.
