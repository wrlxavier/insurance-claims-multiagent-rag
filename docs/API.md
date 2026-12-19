# The assessment API — [M5-04]

The HTTP surface over the [M5-02] use cases. Five endpoints, one uniform error
envelope, citations as structured objects. The graph stays entirely behind
`ClaimAssessmentOrchestrator` — no route, schema or mapper imports LangGraph.

```
POST   /v1/assessments                     submit a claim (queued)  -> 202 + id
GET    /v1/assessments                      list completed, newest   -> 200
GET    /v1/assessments/{id}                 lifecycle + recommendation -> 200
POST   /v1/assessments/{id}/decision        approve / edit / reject  -> 200
GET    /v1/assessments/{id}/audit           durable audit trail      -> 200
GET    /health                              liveness                 -> 200
GET    /ready                               dependency readiness     -> 200 / 503
```

`/demo/*` and `/demo/api/*` are the [M6-03] local demo UI — a static SPA plus
three read-only helper endpoints. Not part of this contract; see
[`DEMO_UI.md`](DEMO_UI.md).

Since [M5-05] the graph runs on a background worker, not in the request. `POST`
persists a job and returns; `GET /v1/assessments/{id}` reports a lifecycle
`status` — `pending` → `running` → `awaiting_review` (or `failed`) — and fills in
the recommendation once it reaches `awaiting_review`. See
[`ASYNC_PROCESSING.md`](ASYNC_PROCESSING.md).

Code:

- `app/src/presentation/app.py` — `create_app()` and the `lifespan` composition
  root (engine, session factory, the two chat models, the retrieval components,
  the LangGraph orchestrator, `SystemClock`, the id minter).
- `app/src/presentation/dependencies.py` — `Depends` providers; one use case per
  request, a fresh read session for the `GET` paths.
- `app/src/presentation/{schemas,mappers}.py` — Pydantic models, pure
  dataclass↔schema conversions.
- `app/src/presentation/errors.py` — the single error→HTTP edge.
- `app/src/presentation/routes/{assessments,health}.py` — the routers (`health.py`
  serves both `/health` and the [M5-06] `/ready`).
- `app/src/presentation/middleware.py` — the [M5-06] request-context middleware
  (correlation id + one structured access line).
- `app/src/infrastructure/observability/` — [M5-06] JSON logging
  (`logging.py`), the correlation-id context var (`correlation.py`) and the
  `/ready` dependency probe (`readiness.py`).
- `app/src/infrastructure/graph/orchestrator.py` — `LangGraphClaimAssessmentOrchestrator`
  and its `_CapturingAuditSink`.
- `app/src/infrastructure/graph/state_mapper.py` — the `state.py` ↔ domain mapper.
- `app/src/infrastructure/graph/verdict_readout.py` — the verdict read (shared
  with `scripts/eval_end_to_end.py`).
- `app/src/infrastructure/clock.py` — `SystemClock`.
- `app/src/infrastructure/rag/retriever_factory.py` — the shared retrieval-stack
  builder.
- `app/src/infrastructure/database/audit_trail_{reader,writer}.py` — the audit
  read model and the transactional writer.

## Bring-up

The full setup — per-OS prerequisites, `.env`, the Compose stack and container
management — is [`docs/GETTING_STARTED.md`](GETTING_STARTED.md). The bare-metal
short version:

```bash
cp .env.example .env          # fill LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / LLM_MODEL_*
make migrate                  # assessment / decision / audit_event tables
make setup-checkpointer       # the LangGraph checkpointer's own tables
make build-index              # raw PDFs -> parsed -> chunks -> Postgres -> embeddings
make serve                    # uvicorn presentation.app:app --reload --port 8000
```

`make serve` runs under the `embed` uv group — the retriever loads the local
sentence-transformers embedder and cross-encoder reranker once at startup and
fails fast with an actionable message if the group or the embedded chunk corpus
is missing. The checkpointer schema is probed at startup too.

## The endpoints

### `POST /v1/assessments`

```json
{ "raw_text": "Bati o carro na traseira de outro veículo...",
  "policy_ref": "15414.610650/2024-59",   // optional; SUSEP process, canonical or 17 digits
  "claim_id": "optional-external-id" }
```

`202 Accepted`, `Location: /v1/assessments/<id>`, body `{"assessment_id": "<id>",
"status": "pending"}`. The claim is queued; a worker runs the graph. Poll
`GET /v1/assessments/{id}`. `policy_ref` is stored on the job and prepended to the
narrative as `[Apólice registrada: processo SUSEP …]` so intake extracts it and
retrieval pre-filters on it.

**Duplicate `claim_id` policy (intentional re-assessment history).** `claim_id`
identifies the business claim narrative, whereas `assessment_id` identifies one
assessment run of it. Submitting the same `claim_id` again intentionally mints a
fresh `assessment_id` and queues a new run — this preserves re-assessment
history (for example, re-submitting after a `failed` job or re-assessing with
updated details), and every completed run for a claim can be retrieved newest
first via `GET /v1/assessments?claim_id=<id>`. Active `pending` / `running` jobs
for a `claim_id` are not blocked either, so a stale `pending` row (from the
commit-before-enqueue window noted in [`ASYNC_PROCESSING.md`](ASYNC_PROCESSING.md))
can never lock a claim out of resubmission.

**Idempotency (`Idempotency-Key` header, optional).** To prevent accidental
double-clicks or client retries from spawning duplicate LLM runs — including
when `claim_id` is omitted and server-minted — send an `Idempotency-Key` header
(non-empty after trimming, up to 255 characters):

- **First request** with key `K`: persists the job with `K` and a SHA-256
  fingerprint of the normalized submission (`raw_text`, canonical `policy_ref`,
  and caller-supplied `claim_id`), commits, enqueues once, and returns `202`.
- **Replay** with the same key `K` and the same normalized payload: returns
  `202 Accepted` with the original `assessment_id` and `Location` header without
  creating or enqueueing a second job (safe under concurrent retries).
- **Conflict** — reusing key `K` with a different payload: returns `409 Conflict`
  with `code: "idempotency_key_conflict"` and `details: {"idempotency_key": K}`.
- **Invalid header** — blank/whitespace-only or > 255 characters: returns `422`
  with `code: "invalid_request"`.
- **Header omitted**: every `POST` starts a new assessment run.

**Clarification is non-interactive on this endpoint.** The worker runs the
`intake <-> clarification` loop autonomously with no `interrupt()` and no reply
channel for claimant follow-ups (`POST /v1/assessments/{id}/decision` only
resolves the final `human_review` checkpoint). If `intake` leaves
`missing_information` non-empty (for example, when `raw_text` omits the event
date or damage severity/amount), the graph loops up to
`MAX_CLARIFICATION_ROUNDS = 2` (`intake ×3`, `clarification ×2`), appending
previously generated questions to the prompt on each pass, then routes through
`clarification_exhausted` → `recommendation` → `human_review` without running
retrieval. The generated questions stay internal to `ClaimState`
(`clarification_questions`) and are not exposed by `GET /v1/assessments/{id}`
or `GET /v1/assessments/{id}/audit`. Incomplete narratives therefore still incur
fast-model token usage across every round while ending at
`verdict: "insufficient_information"`, `citations: []`, `is_grounded: false`,
`context_sufficient: null`, and `clarification_exhausted: true`. Include event
date, location, vehicle usage, damage description, and severity or estimated
amount in `raw_text` when exercising the full RAG path (see
[`CLARIFICATION_LOOP.md`](CLARIFICATION_LOOP.md) and
[`GETTING_STARTED.md`](GETTING_STARTED.md)).

### `GET /v1/assessments/{id}`

The lifecycle view. While the run is queued or failed there is no
recommendation yet — the verdict/prose/citation fields are `null` / `[]` and
`error` carries the failure cause:

```json
{ "assessment_id": "...", "claim_id": "...", "status": "pending",
  "error": null, "verdict": null, "citations": [], "is_grounded": false,
  "created_at": "2026-09-04T12:00:00Z", "decision": null }
```

Once `status` reaches `awaiting_review` (or `decided`) it is the full aggregate
(illustrative values — exact `verdict`, `confidence`, `reasoning`, `citations`,
and `relevance_score` vary per LLM run; when the non-interactive clarification
loop exhausts before retrieval, `verdict` is `"insufficient_information"`,
`confidence` is `0.0`, `is_grounded` is `false`, `citations` is `[]`,
`context_sufficient` is `null`, `clarification_exhausted` is `true`, and
`missing_information` lists the unresolved tags):

```json
{ "assessment_id": "...", "claim_id": "...", "status": "awaiting_review",
  "error": null,
  "verdict": "compatible", "reasoning": "...", "recommended_action": "...",
  "confidence": 0.72, "is_grounded": true,
  "citations": [ { "clause_id": "...", "document_id": "...",
                   "susep_process": "15414.610650/2024-59",
                   "clause_type": "coverage", "excerpt": "...",
                   "relevance_score": 0.83,
                   "retrieval_source": "rerank" } ],
  "consistency_flags": [ { "check": "...", "severity": "attention",
                           "detail": "...", "source": "deterministic" } ],
  "context_sufficient": true, "clarification_exhausted": false,
  "missing_information": [], "created_at": "2026-09-03T12:00:00Z",
  "decision": null }
```

`status` is one of `pending`, `running`, `awaiting_review`, `decided`, `failed`.
On each citation, `retrieval_source` is `"rerank"` (cross-encoder scored,
`relevance_score >= 0.0`) or `"exclusion_co_retrieval"` (structurally injected
exclusion that never ran through the cross-encoder, `relevance_score: null`).

### `GET /v1/assessments`

The collection endpoint lists **completed** assessments (`awaiting_review` /
`decided`) — queued and failed jobs are not here. Takes `claim_id`, `status`
(`awaiting_review` / `decided`), `limit` (>0, default 50) and `offset` (>=0),
newest first.

### `POST /v1/assessments/{id}/decision`

```json
{ "decision": "approve" | "edit" | "reject",
  "notes": "conferido",
  "edited": {                         // required iff decision == "edit"
    "verdict": "incompatible", "reasoning": "...", "recommended_action": "...",
    "confidence": 0.6,
    "citations": [ { "clause_id": "...", "document_id": "...",
                     "susep_process": "...", "clause_type": "exclusion",
                     "excerpt": "..." } ] } }
```

`200 OK` with the settled aggregate. The system's verdict/prose/citations are
**unchanged** — an `edit` lives entirely in `decision.edited_assessment`. Every
cited clause on an `edit` is validated against the corpus before the graph is
resumed.

### `GET /v1/assessments/{id}/audit`

```json
{ "assessment_id": "...",
  "entries": [ { "sequence": 0, "timestamp": "...", "node": "retrieval",
                 "action": "retrieve_clauses", "model": null, "confidence": null,
                 "node_input": "...", "payload": null },
               ... ,
               { "sequence": 6, "node": "human_review",
                 "action": "human_decision:approve",
                 "payload": { "decision": "approve", "notes": "conferido", ... } } ] }
```

Empty (`"entries": []`) until a decision is submitted — the durable trail is
written once, at the human checkpoint.

### `GET /health` and `GET /ready` — [M5-06]

`GET /health` is liveness: `200 {"status": "ok"}`, no dependency touched, so a
load balancer can tell the process is up even while a dependency is down.

`GET /ready` is readiness — it probes Postgres, Redis and the vector index (the
`chunk` table must be migrated **and** carry embedded rows):

```json
{ "status": "ready",
  "checks": { "postgres": { "status": "ok" },
              "redis": { "status": "ok" },
              "vector_index": { "status": "ok", "detail": "4540 embedded chunks" } } }
```

`200` when every check passes, `503` with `"status": "degraded"` and the failing
check carrying `{"status": "error", "detail": "<why>"}` otherwise — a caller
reads the body to see which dependency is down, not just the status.

## Structured logging & correlation IDs — [M5-06]

The service logs one JSON object per line to stdout — `timestamp` (ISO-8601
UTC), `level`, `logger`, `message`, `correlation_id`, plus any event fields. Set
`LOG_FORMAT=text` for readable lines on a local `make serve`; `LOG_LEVEL`
controls verbosity.

Every request carries a **correlation id**: taken from `X-Correlation-ID` (or
`X-Request-ID`) when the caller sends one, minted otherwise, and echoed on the
response as `X-Correlation-ID`. The middleware emits one access line per request
(`{"message": "request", "path", "method", "status", "duration_ms", "correlation_id"}`).

The id propagates into the assessment run: the orchestrator binds it for the
graph invocation and puts it in the graph `config` metadata, so every node run
logs a correlation-tagged `node.start` / `node.completed` line
(`infrastructure.graph.node`) and every LLM call carries it. On the async path
the id rides the RQ job across Redis and the worker re-binds it, so a worker's
node logs trace back to the `POST` that queued the claim.

Since [M5-07] the same id also tags the run's **trace**, and each run logs a
`trace.started` line carrying `trace_id` and a ready-made `trace_url` — so a log
line leads to the trace, and a correlation id from a log line finds it in
Langfuse's search. See [`docs/OBSERVABILITY.md`](OBSERVABILITY.md) for the span
tree, how to read one, and how to turn tracing off.

## Errors

Uniform envelope; `code` is stable, branch on it:

```json
{ "error": { "code": "assessment_not_found", "message": "...",
             "details": { "assessment_id": "..." } } }
```

| code | HTTP | when |
| --- | --- | --- |
| `assessment_not_found` | 404 | `GET` / decision / audit on an unknown id |
| `assessment_already_decided` | 409 | a decision on a settled assessment |
| `idempotency_key_conflict` | 409 | an `Idempotency-Key` reused on `POST /v1/assessments` with a different payload (`details.idempotency_key`) |
| `unknown_clause` | 422 | an `edit` cites a clause absent from the corpus (`details.clause_ids`) |
| `citation_required` | 422 | an `edit` cites nothing |
| `invalid_susep_process` / `invalid_value_object` / `verdict_not_permitted` | 422 | a malformed `policy_ref` or `edited` payload |
| `invalid_request` | 422 | an `edit` without a payload, a non-`edit` carrying one, bad paging, or a blank / > 255-char `Idempotency-Key` |
| `request_validation_error` | 422 | the body failed schema validation (`details.errors`) |
| `orchestrator_contract_error` | 502 | `resume` did not finish (a bad `start` is a `failed` job, not an error here) |
| `internal_error` | 500 | anything unexpected — logged, no traceback in the body |

## Results

`tests/integration/test_assessment_api.py` runs the decision flow against real
Postgres (the assessment/decision/audit/job tables and the LangGraph
checkpointer) with a canned-output model and a one-clause stub retriever. It
stubs the [M5-05] queue with an *inline* one that runs `RunAssessment`
synchronously on enqueue, so `POST` → `GET awaiting_review` + a `compatible`
recommendation + a structured citation → `GET …/audit` is empty → `POST
…/decision {approve}` → 200 `decided` → `GET` shows the system verdict unchanged
beside the decision → `GET …/audit` ends in `human_review` /
`human_decision:approve` with the decision in `payload`. A second decision
returns 409. The `reject` and `edit` paths, the unknown-clause 422, the
unknown-id 404, and the transactional fold (a `SELECT count(*) FROM audit_event`
proving the trail committed with the `DECIDED` record) are covered too. The real
Redis round-trip — submission → worker → completion, transient retry, dead-letter
— is `tests/integration/test_assessment_queue.py` (see
[`ASYNC_PROCESSING.md`](ASYNC_PROCESSING.md)).

## Findings

1. **`POST` is non-blocking as of [M5-05].** It persists an `AssessmentJob` in
   `pending` and enqueues it; a worker (`make worker`) runs the graph. `GET
   /v1/assessments/{id}` reports `pending` → `running` → `awaiting_review` (or
   `failed`, with the cause in `error`). Details, the retry/back-off policy and
   the dead-letter path: [`ASYNC_PROCESSING.md`](ASYNC_PROCESSING.md).
2. **The audit trail is empty before a decision.** By [M4-09] design the durable
   trail is written once, in `human_review`, after the analyst decides. `GET
   …/audit` on an `AWAITING_REVIEW` assessment is `200 {"entries": []}`, not a
   404.
3. **`policy_ref` is a text header, not a graph change.** It is byte-identical to
   the measured headline arm of `scripts/eval_end_to_end.py` — no new code path,
   no eval re-run.
4. **The transactional fold uses a capturing sink.** On `resume` the graph's
   trail is captured in `OrchestratorResult.audit_records` and written by the
   use case in the same transaction as the settled record, through
   `UnitOfWork.audit`. One `commit()`, both or neither. The append is idempotent,
   so a decision retry after a mid-write crash is a no-op.
5. **An `edit` drops consistency flags.** `EditedAssessmentInput` → domain
   `Assessment` carries none. Flags are attention points kept beside the verdict,
   not part of the decision.

## What this leaves for later

- **[M5-05] done** — Redis/RQ queue, `ASSESSMENT_WORKER_CONCURRENCY`,
  retry-with-backoff on transient provider faults, dead-letter, and the
  `pending` / `running` / `failed` lifecycle behind the non-blocking 202.
  See [`ASYNC_PROCESSING.md`](ASYNC_PROCESSING.md).
- **[M5-06] done** — `GET /ready` with per-check detail, JSON logs to stdout, and
  correlation-id propagation from the request into every node and LLM call. See
  "Structured logging & correlation IDs" above.
- **[M5-09] done** — the Compose `api` / `worker` services, the Dockerfile,
  and the CI image build. See [`DEPLOYMENT.md`](DEPLOYMENT.md). The
  proxy-header / trusted-host middleware from `ObservabilitySettings` stays
  unwired — it would matter behind a reverse proxy, and this stack publishes
  `api` directly with none in front.
- A pooled checkpointer connection (`docs/DATABASE.md` "the M5 shape") — the
  adapter opens one per `start` / `resume` today.
