# Authentication and authorisation

How the API decides who is calling and what they may touch. Settings live in
`backend/.env.example` (the **Token validation** and **AUTH_*** sections) and in
[`configuration.md`](configuration.md).

## Modes

| `AUTH_MODE` | Meaning |
|---|---|
| `disabled` | Local development only. Every request is the fixed local user (`AUTH_DEV_USER`). The API logs a warning at start. |
| `oidc` | The browser signs in with OpenID Connect (authorisation code + PKCE) and sends a bearer token. The API validates it against the issuer's signing keys. |

`AUTH_REQUIRE_PRODUCTION=true` makes the API refuse to start with auth off, and
with interactive docs on. Set it in every deployed environment.

## What a token must satisfy (oidc)

- Signed by one of the issuer's published keys (RS256). Keys are fetched once and
  cached; an unknown key id causes at most one refetch per
  `AUTH_JWKS_MIN_REFRESH_SECONDS` (default 300), so a flood of forged key ids cannot
  hammer the identity provider.
- Issuer is in `AUTH_ISSUERS`; audience is `AUTH_API_AUDIENCE` (or the client id).
- Not expired, with `AUTH_CLOCK_SKEW_SECONDS` of leeway (default 60).
- Carries the `AUTH_REQUIRED_SCOPE` (default `access_as_user`) when it is an access token.

**Transition:** the current browser client still sends its ID token, so
`AUTH_ACCEPT_ID_TOKEN=true`. Once the client signs in through MSAL and sends an access
token (plan 11), set it to `false`; ID tokens are then rejected with 401.

## Who may touch what

- Every `/api/v1` route needs a signed-in user.
- A route with `{job_id}` in its path carries the `require_job_access` dependency, and a
  training-run route carries `require_run_access`. Both return **404** — not 403 — when
  the job or run is missing *or* belongs to someone else, so ids cannot be probed.
- `backend/foundry_api/tests/test_route_authorisation.py` walks the route table and
  fails if a new `/api/v1` route lacks the right dependency. Add the dependency to the
  router or route; do not rely on the handler remembering.
- Legacy routes (`/tracking/...`, `/datasets/...`, `/review/...`) still check ownership
  inside each handler. They go away with the old client.
- Workers authenticate to `/internal/v1/worker` with `WORKER_SHARED_SECRET` (at least
  32 random bytes). They never see user tokens.

## Hardening already in place

- Security headers on every response; request-body size cap; per-user (else per-IP)
  rate limits on reads and writes (`RATE_LIMIT_*`).
- CORS limited to `CORS_ORIGINS` with an explicit list of methods and headers.
- Interactive docs off unless `API_DOCS_ENABLED` (default on only with auth disabled).
- `last_login` is written at most once per hour per user; resolved users are cached for
  `AUTH_USER_CACHE_TTL_SECONDS`, so a suspension takes effect within that time.
- Tokens never travel in a URL. Live updates use `fetch` streaming with the header.

## Not done yet

- **Cutover to access tokens.** The new web app (`web/`) signs in with MSAL (authorisation
  code + PKCE, tokens in `sessionStorage`), sends an access token for the API scope, renews it
  silently, and shows a "session ended" prompt instead of redirecting mid-work. The old client
  still sends an ID token, so `AUTH_ACCEPT_ID_TOKEN` stays `true` until it is retired.
- Entra app registrations (API app with `access_as_user`, SPA app, worker role) are not
  scripted; create them by hand and set the variables above.
- One shared auth package for all services, and audit events for sign-in, denied
  access and deletions.
- Content-Security-Policy for the SPA host (written for the Static Web App config in
  `infra/`, not deployed).
