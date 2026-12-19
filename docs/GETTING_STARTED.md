# Getting started

Everything needed to clone this repository and reproduce its behaviour on a
clean machine — Linux, macOS or Windows. It covers prerequisites, `.env`
configuration, running the stack through Docker Compose (and the bare-metal dev
loop), managing the containers, and a full worked session against the API.

The design rationale for the Compose stack is separate, in
[`DEPLOYMENT.md`](DEPLOYMENT.md); the endpoint reference is [`API.md`](API.md).
This document is the *how*.

---

## 1. What you get

Two application processes — an **API** (`FastAPI`/`uvicorn`) and a **worker** —
sharing one image, backed by **Postgres + pgvector** (the dense retrieval index,
the LangGraph checkpointer, the audit trail) and **Redis** (the assessment
queue). You submit a claim narrative to the API; a worker runs the LangGraph
pipeline (intake → clarification loop → hybrid retrieval → parallel
compatibility/consistency assessment → recommendation → a human checkpoint); you
poll for the result, submit a decision, and read the audit trail.

---

## 2. Prerequisites

**Host prerequisites (all paths, including Compose)**

- **Docker Engine 24+ with Compose v2** (`docker compose`, not the legacy
  `docker-compose`). Docker Desktop includes both.
- **`git` and GNU `make`**.
- **[`uv`](https://docs.astral.sh/uv/) and Python 3.12** — required on the host
  even for the Compose path, because `make fetch-demo-artifacts` and
  `make build-index` run on the host via `uv run` (including the `embed` uv
  group for `make embed-chunks`), as do the bare-metal dev loop and test suite.
- An **LLM API key** for direct OpenAI or an OpenAI-compatible gateway (see
  §3). Required for running assessments (and for `make parse` / uncached
  classification).
- **RAM:** `api` and each worker load the embedder and cross-encoder (~3.1 GB
  per process). The default `ASSESSMENT_WORKER_CONCURRENCY=1` keeps the Compose
  stack usable on a 16 GB RAM host; see §3 before raising it.
- **Disk:** the built Docker image is **~9 GB** (mostly PyTorch CUDA wheels,
  even on CPU-only hosts), plus **~1.2 GB** of Hugging Face model weights cached
  in the `hf_cache` volume, **~11.0 MB** for the fetched corpus release
  (`m1-artifacts-v2`), and **~31.3 MB** download / **~74.6 MB** extracted for
  the fetched embedding cache (`m3-embedding-cache-v1`).

**Container runtime (bundled in `insurance-claims-assessment:local`)**

The `migrate`, `api`, and `worker` containers already include Python 3.12, the
locked dependencies (including the `embed` group), `curl`, and `procps`. The
Tesseract binary is intentionally *not* installed in the image.

**Linux** — Docker Engine from your distro or Docker's apt/yum repo; `make` from
the distro package (`build-essential` / `make`).

**macOS** — Docker Desktop (Apple Silicon and Intel both work; the image base is
multi-arch). `make` ships with the Xcode Command Line Tools (`xcode-select
--install`). Make sure Docker Desktop's disk allocation has room for the ~9 GB
image and ~1.2 GB `hf_cache` volume noted above.

**Windows** — Docker Desktop with the **WSL2 backend**, and run every command
from a **WSL2 shell** (e.g. Ubuntu), where `make` is available
(`sudo apt install make`). Git Bash on its own is not enough: it has no `make`,
and bind-mount path translation is unreliable. Clone the repo *inside* the WSL2
filesystem, not under `/mnt/c`, or the `./build` bind mount will be slow.

**Only for `make parse` (rebuilding from raw PDFs without
`make fetch-demo-artifacts` or `make fetch-corpus-artifacts`):** `tesseract-ocr`
plus `tesseract-ocr-por` (for the two policy PDFs with no text layer), and
`LLM_*` credentials in `.env`.

---

## 3. Configure `.env`

```bash
cp .env.example .env
```

`.env.example` is annotated in full. The defaults already match the bundled
Compose services **with tracing disabled** (`TRACING_ENABLED=false`), so for the
default untraced stack the only values you must supply are the LLM ones. If you
enable self-hosted Langfuse (`--profile tracing`), also fill the five required
`LANGFUSE_*` values listed in §9.

### Must set

| Key | What it is |
| --- | --- |
| `LLM_PROVIDER` | the client family — `openai` for direct OpenAI or any OpenAI-compatible gateway (OpenRouter, a local proxy, …) |
| `LLM_BASE_URL` | **required for OpenRouter / custom gateways** (e.g. `https://openrouter.ai/api/v1`); **optional for direct OpenAI** (leave blank to use the SDK default) |
| `LLM_API_KEY` | your key for that provider or gateway |
| `LLM_MODEL_FAST` | the fast model — intake, clarification, consistency, the recommendation prose |
| `LLM_MODEL_REASONING` | the reasoning model — the compatibility verdict |

The model itself is entirely your choice — any model id your gateway serves
works, with no code change. `LLM_FAST_PROVIDER_ORDER` /
`LLM_REASONING_PROVIDER_ORDER` (and the vision/classification equivalents in
`.env.example`) are **unset by default, meaning no pin**: an OpenRouter-style
gateway falls back to its own routing for whichever model you name. Only set
one of these if you're on OpenRouter and want to pin a model to a specific
upstream route — and only to a route that actually serves *your* model, since
a route validated for a different model returns HTTP 404:

| Key | Example |
| --- | --- |
| `LLM_FAST_PROVIDER_ORDER` | `["streamlake/fp8"]` |
| `LLM_REASONING_PROVIDER_ORDER` | `["novita/fp8"]` |

If you also want cost figures in evaluation reports (`make eval-performance`,
`make escalate-vision-boundaries`) and Langfuse traces to be accurate, set
`LLM_{FAST,REASONING,VISION}_{INPUT,OUTPUT}_COST_PER_1M_TOKENS_USD` to your
chosen model's own per-1M-token list price. **Blank values default to `0.0` and
compute as `$0.00` even when real tokens are consumed** — the app does not
query OpenRouter or OpenAI billing APIs automatically, rather than guessing at a
price validated for a different model or route. `make eval-performance` emits an
explicit warning whenever tokens are consumed while pricing is `0.0`.

A concise **direct OpenAI** setup (leave `LLM_BASE_URL` blank, and do **not** set
`LLM_*_PROVIDER_ORDER` / `LLM_*_ALLOW_FALLBACKS` — those emit OpenRouter's
`extra_body.provider` field, which direct OpenAI may reject):

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=
LLM_API_KEY=sk-...
LLM_MODEL_FAST=<fast-model>
LLM_MODEL_REASONING=<reasoning-model>
```

A concrete, known-good **OpenRouter** configuration (the one behind
[`PERFORMANCE.md`](PERFORMANCE.md)) — reproduce it exactly, or use it as a
template for your own model choice:

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL_FAST=deepseek/deepseek-v4-flash-0731
LLM_MODEL_REASONING=deepseek/deepseek-v4-pro-0813
LLM_FAST_PROVIDER_ORDER=["streamlake/fp8"]
LLM_REASONING_PROVIDER_ORDER=["novita/fp8"]
LLM_FAST_INPUT_COST_PER_1M_TOKENS_USD=0.14
LLM_FAST_OUTPUT_COST_PER_1M_TOKENS_USD=0.28
LLM_REASONING_INPUT_COST_PER_1M_TOKENS_USD=1.1154
LLM_REASONING_OUTPUT_COST_PER_1M_TOKENS_USD=3.3462
```

To use a different model — say Google's Gemini via OpenRouter — change
`LLM_MODEL_FAST`/`LLM_MODEL_REASONING` (and `LLM_BASE_URL` if you're not using
OpenRouter); nothing else here, or in the code, is tied to any specific model
or provider.

`LLM_MODEL_VISION` (e.g. `google/gemini-3.8-flash`) is **optional** — it is only
used by `make escalate-vision-boundaries` and
`make validate-parsing-quality-sample`, neither of which is on the assessment
path.

### Leave as-is

`DATABASE_HOST` / `DATABASE_PORT` / `DATABASE_USER` / `DATABASE_PASSWORD` /
`DATABASE_NAME`, `REDIS_URL`, `TEST_DATABASE_URL` / `TEST_REDIS_URL`,
`API_PORT` (`8000`), `LOG_FORMAT` (`json`; set `text` for readable local lines),
`TRACING_ENABLED` (`false`) and the blank `LANGFUSE_*` keys (see §9 to opt in),
`EMBEDDING_MODEL`, `RERANKER_MODEL`, `EMBEDDING_BATCH_SIZE` (`64`) /
`EMBEDDING_DEVICE` (`auto`; see §4 for 4 GB VRAM tuning), and the
`ASSESSMENT_*` queue knobs all have working defaults. Inside the Compose
network the app reaches Postgres, Redis and Langfuse by service name, so
`compose.yaml` overrides `DATABASE_HOST`, `REDIS_URL` and `LANGFUSE_HOST` for
the containers automatically — [`DEPLOYMENT.md`](DEPLOYMENT.md) explains the
split.

> **Memory footprint (`ASSESSMENT_WORKER_CONCURRENCY=1`).** `api` and each
> worker process load the embedder and cross-encoder (~3.1 GB per process, plus
> the prompt-injection classifier if enabled). Both `.env.example` and
> `compose.yaml` default to `1` worker so `api` + `worker` stay usable on a
> 16 GB RAM host (and a 4 GB VRAM GPU). At concurrency `2`, `api` + 2 workers
> consume ~9.3 GB+ in Python processes alone before Postgres, Redis, Docker, or
> optional Langfuse — only raise it explicitly if you have headroom.

> **Do not set `DATABASE_URL`.** It is blank by default on purpose. If it is
> set, `DatabaseSettings` prefers it and the Compose `DATABASE_HOST: postgres`
> override stops working — the containers then try to reach Postgres at
> `localhost` and fail. Use the discrete `DATABASE_*` keys.

---

## 4. Run the stack — Docker Compose (recommended)

From a clean clone, with `.env` filled in:

```bash
# 1. Infrastructure first. api/worker read data files at startup and will
#    crash-loop if they start before the index exists.
docker compose up -d postgres redis

# 2. Download the pre-processed corpus (m1-artifacts-v2, ~11.0 MB) and the
#    pre-computed embedding cache (m3-embedding-cache-v1, ~31.3 MB compressed /
#    ~74.6 MB extracted). No OCR, no LLM_* calls, and no ~41-min CPU pass.
make fetch-demo-artifacts

# 3. Populate the searchable index from the downloaded caches in a few seconds.
make build-index

# 4. Build the ~9 GB image, run migrations once, start api + worker.
docker compose up -d --build
```

**About step 2 & step 3.** Both run on the host via `uv` (and Python 3.12).
`make fetch-demo-artifacts` fetches both published GitHub Releases in one step:
`m1-artifacts-v2` (pre-processed `build/parsed_clauses.*`, `build/chunks.*`,
`build/chunks_manifest.json`, and `data/cache/clause_trees/`) and
`m3-embedding-cache-v1` (`data/cache/embeddings/cache.jsonl`, **4,385 unique
vectors**, ~31.3 MB compressed / ~74.6 MB extracted). With both caches in place,
`make build-index` skips `parse` and `build-chunks` and replays all **4,540
chunks** into Postgres in **~2.5 s** without loading PyTorch weights or calling
an LLM (no `LLM_*` credentials or Tesseract needed). If you intentionally
update `build/parsed_clauses.jsonl` later, run `make build-chunks` explicitly,
since `build/chunks.jsonl` is an order-only prerequisite.

**About step 4.** `docker compose up -d --build` builds
`insurance-claims-assessment:local` (~9 GB, mostly PyTorch CUDA wheels even on
CPU-only hosts), runs the one-shot `migrate` service (`alembic upgrade head` +
the LangGraph checkpointer's own schema) to completion, then starts `api` and
`worker` (downloading ~1.2 GB of Hugging Face weights into the `hf_cache`
volume on first run). Both wait on `migrate` succeeding and on Postgres/Redis
being healthy.

### Verify

```bash
docker compose ps                       # migrate = exited (0); api, worker = healthy
curl -s localhost:8000/health           # {"status":"ok"}
curl -s localhost:8000/ready            # 200 once the chunk table has embedded rows
curl -s -o /dev/null -w '%{http_code}\n' localhost:8000/demo/   # 200 — the demo UI
```

`GET /ready` returns **503** with `"vector_index": {"status": "error", ...}`
while the `chunk` table is empty — that is expected before `make build-index`
has loaded and embedded the corpus, and it is why the container healthcheck uses
`/health`, not `/ready`.

### Rebuilding from scratch (optional)

Only needed if you want to skip the published caches and regenerate artifacts
locally:

- **Regenerate embeddings only:** `make fetch-corpus-artifacts && make build-index`
  downloads only the pre-processed corpus (`m1-artifacts-v2`) and computes all
  vectors locally (**~41 min on CPU**, **$0 in API cost**). On a **4 GB VRAM
  GPU** (e.g. RTX 3050 Laptop, ~3.7 GiB usable), the default
  `EMBEDDING_BATCH_SIZE=64` can trigger `torch.OutOfMemoryError`.
  `make embed-chunks` clears the CUDA cache and halves the batch size
  automatically (`64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1`), falling back to CPU if
  OOM persists at `batch_size=1` when `EMBEDDING_DEVICE=auto` (the default). To
  avoid initial OOM retries, try `EMBEDDING_BATCH_SIZE=8` or `16` in `.env` as a
  starting point (not yet benchmarked on the RTX 3050), or force CPU directly
  with `EMBEDDING_DEVICE=cpu` or `CUDA_VISIBLE_DEVICES="" make embed-chunks`.
- **Regenerate from raw PDFs:** `make parse` rebuilds the parsed-clause corpus
  from `data/policies/raw/` (requires `tesseract-ocr`, `tesseract-ocr-por`, and
  `LLM_*` credentials in `.env`; follow with `make build-index` to chunk, load,
  and embed).

---

## 5. Manage the containers

| Task | Command |
| --- | --- |
| Status | `docker compose ps` |
| Follow logs | `docker compose logs -f api` · `docker compose logs -f worker` |
| Restart one service | `docker compose restart api` |
| Pick up a re-`make build-index` (new corpus) | `docker compose restart api worker` — `./build` is bind-mounted, no rebuild needed |
| Rebuild after a code change | `docker compose up -d --build` |
| Stop everything (keep data) | `docker compose stop` |
| Tear down (keep volumes) | `docker compose down` |
| Tear down **and wipe** DB + model cache | `docker compose down -v` — next start re-downloads ~1.2 GB of model weights |
| Add self-hosted tracing | `docker compose --profile tracing up -d` (see §9) |

**Before `make test-integration`, stop the worker.** The Compose `worker` and
the integration tests share the Redis queue name `assessments`; a running worker
races the tests for their fake jobs and they hang. `docker compose stop worker`
first ([`DEPLOYMENT.md`](DEPLOYMENT.md), "Known limitation").

The ~9 GB image is expected — it is PyTorch's default CUDA wheels, pulled in
transitively even though retrieval runs on CPU.

---

## 6. Run the stack — bare-metal dev loop

For hot-reload development, run only the infrastructure in containers and the
app on the host. Do **not** run this and the containerised `api`/`worker` at the
same time — they bind the same port.

```bash
docker compose up -d postgres redis
make migrate                # Alembic: assessment / decision / audit_event tables
make setup-checkpointer     # the LangGraph checkpointer's own tables (outside Alembic)
make build-index            # same index build as §4 step 3
make serve                  # uvicorn presentation.app:app --reload --port 8000
make worker                 # the queue workers — in a second shell
```

`make serve` and `make worker` run under the optional `embed` uv group
(`sentence-transformers` + `torch`); the first run installs it. Both fail fast
with an actionable message if the checkpointer schema or the embedded chunk
corpus is missing.

---

## 7. The demo UI

Open **`http://localhost:8000/`** (it redirects to `/demo/`). A single static
page that drives the same `/v1` API the rest of this section curls: submit a
claim or pick a prepared example, watch the pipeline stepper advance, read the
recommendation with each citation rendered as the full clause text plus its page
span, then approve / edit / reject at the human checkpoint and read the audit
trail. It is served by the `api` container — no separate service. Details in
[`DEMO_UI.md`](DEMO_UI.md).

---

## 8. Use the API

Full endpoint reference, the error envelope and the `code` table are in
[`API.md`](API.md). A complete session:

### Submit a claim

```bash
curl -s -i -X POST localhost:8000/v1/assessments \
  -H 'Content-Type: application/json' \
  -d '{
        "raw_text": "Em 10/12/2026, durante a vigência da minha apólice, ao dar ré na garagem de casa bati a traseira do meu carro de passeio (uso particular) contra o portão. Houve apenas danos materiais no para-choque e na tampa traseira, com orçamento estimado de conserto em R$ 4.500,00. O limite de cobertura de casco da apólice cobre o valor do reparo e quero acionar o seguro ciente da franquia aplicável.",
        "policy_ref": "15414.610650/2024-59",
        "claim_id": "CLAIM-2026-0007"
      }'
```

- `raw_text` — **required**, the claimant's narrative. Include the event date,
  where it happened, vehicle usage, damage details, and severity or estimated
  repair amount so `intake` clears without missing-information tags.
- `policy_ref` — optional SUSEP process number (canonical `NNNNN.NNNNNN/NNNN-NN`
  or 17 digits). It is stored on the job and prepended to the narrative as
  `[Apólice registrada: processo SUSEP …]` so intake extracts it and retrieval
  pre-filters on the right product.
- `claim_id` — optional external id; one is minted otherwise.

> **Clarification is non-interactive on `POST /v1/assessments`.** There is no
> `interrupt()` pause or reply endpoint for claimant follow-ups — the only pause
> is the final `human_review` checkpoint. If `intake` flags missing facts (see
> `MISSING_INFO_GUIDE` in `app/src/infrastructure/graph/prompts/intake.py`, e.g.
> `data_evento_vigencia` or `valor_franquia_limite`), the worker runs
> `intake <-> clarification` autonomously up to `MAX_CLARIFICATION_ROUNDS = 2`
> (`intake ×3`, `clarification ×2`), appending previously generated questions to
> the system prompt on each round, then routes through
> `clarification_exhausted` → `recommendation` without running retrieval. The
> generated questions stay internal to `ClaimState` (they are not returned by
> `GET /v1/assessments/{id}` or `/audit`), and the loop still spends fast-model
> tokens comparable to a full RAG run (in the issue #159 reproduction: 12,921
> tokens / 52.79 s with no retrieval vs. 12,972 tokens / 30.18 s on the complete
> payload above). See [`CLARIFICATION_LOOP.md`](CLARIFICATION_LOOP.md) and
> [`API.md`](API.md).

Response — **202 Accepted**, `Location: /v1/assessments/<id>`:

```json
{ "assessment_id": "a1b2c3d4-...", "status": "pending" }
```

### Poll for the result

```bash
curl -s localhost:8000/v1/assessments/a1b2c3d4-...
```

`status` moves `pending → running → awaiting_review` (or `failed`). While it is
not ready:

```json
{ "assessment_id": "a1b2c3d4-...", "claim_id": "CLAIM-2026-0007",
  "status": "running", "error": null, "verdict": null, "citations": [],
  "is_grounded": false, "created_at": "2026-09-07T12:00:00Z", "decision": null }
```

Once `status` is `awaiting_review` it is the full aggregate. The example below
shows the response shape when the complete narrative reaches retrieval (exact
`verdict`, `reasoning`, `confidence`, `citations`, and `relevance_score` vary
across non-deterministic LLM runs and model routes; `compatible` means the
event does not contradict the product's filed conditions, not that a claim
would be paid — see [`SCOPE.md`](SCOPE.md)):

```json
{ "assessment_id": "a1b2c3d4-...", "claim_id": "CLAIM-2026-0007",
  "status": "awaiting_review", "error": null,
  "verdict": "compatible",
  "reasoning": "O evento descrito — colisão da traseira do veículo do segurado ...",
  "recommended_action": "Encaminhar para revisão humana: nenhuma cláusula de exclusão recuperada contradiz o evento; confirmar com as cláusulas citadas.",
  "confidence": 0.72, "is_grounded": true,
  "citations": [
    { "clause_id": "1:condicoes-contratuais-gerais-para-as-coberturas-de-automovel-rcfv-disposicoes-preliminares/9/9.1.2",
      "document_id": "1",
      "susep_process": "15414.610650/2024-59", "clause_type": "coverage",
      "excerpt": "A presente cobertura tem por objetivo indenizar o proprietário pelos prejuízos que venha sofrer em consequência de danos materiais ao veículo segurado, provenientes de: a) colisão, abalroamento ou capotagem acidentais; ...",
      "relevance_score": 0.83, "retrieval_source": "rerank" }
  ],
  "consistency_flags": [],
  "context_sufficient": true, "clarification_exhausted": false,
  "missing_information": [],
  "created_at": "2026-09-07T12:00:00Z", "decision": null }
```

If an incomplete narrative is submitted instead (such as omitting the event date
or damage severity/amount), the run skips retrieval after exhausting the
non-interactive clarification loop and returns an ungrounded
`insufficient_information` aggregate (again, illustrative `missing_information`
tags depending on what `intake` flags):

```json
{ "assessment_id": "a1b2c3d4-...", "claim_id": "CLAIM-2026-0007",
  "status": "awaiting_review", "error": null,
  "verdict": "insufficient_information",
  "reasoning": "O segurado não forneceu informações suficientes para avaliar o evento. Cláusulas consideradas: —. Informações pendentes: data_evento_vigencia, valor_franquia_limite.",
  "recommended_action": "Solicitar ao segurado as informações pendentes antes de retomar a análise: data_evento_vigencia, valor_franquia_limite.",
  "confidence": 0.0, "is_grounded": false,
  "citations": [],
  "consistency_flags": [],
  "context_sufficient": null, "clarification_exhausted": true,
  "missing_information": ["data_evento_vigencia", "valor_franquia_limite"],
  "created_at": "2026-09-07T12:00:00Z", "decision": null }
```

`status` is one of `pending`, `running`, `awaiting_review`, `decided`, `failed`.
A `failed` job carries the cause in `error`.

### Submit the human decision

```bash
curl -s -X POST localhost:8000/v1/assessments/a1b2c3d4-.../decision \
  -H 'Content-Type: application/json' \
  -d '{ "decision": "approve", "notes": "Conferido contra as condições gerais." }'
```

`decision` is `approve`, `edit` or `reject`. For `edit`, add an `edited` object
carrying `verdict` / `reasoning` / `recommended_action` / `confidence` /
`citations` (every cited clause is validated against the corpus before the graph
resumes). The system's own verdict, prose and citations are **never
overwritten** — an edit lives in `decision.edited_assessment`. Returns
**200 OK** with the settled aggregate; a second decision returns **409**.

### Read the audit trail

```bash
curl -s localhost:8000/v1/assessments/a1b2c3d4-.../audit
```

`{"entries": []}` until a decision is submitted — the durable trail is written
once, at the human checkpoint. After that it is the per-node record ending in
`human_review` / `human_decision:approve` with the decision in `payload`.

### List completed assessments

```bash
curl -s 'localhost:8000/v1/assessments?status=awaiting_review&limit=20'
```

Lists `awaiting_review` / `decided` only (not queued or failed), newest first;
accepts `claim_id`, `status`, `limit`, `offset`.

### Correlation ids

Send `X-Correlation-ID: <anything>` and it is echoed on the response and tagged
on every log line the request and its worker run emit — `docker compose logs
worker | grep <id>` follows one claim end to end. See
[`OBSERVABILITY.md`](OBSERVABILITY.md).

---

## 9. Optional components

**Tracing (self-hosted Langfuse).** Off by default (`TRACING_ENABLED=false`).
All five required Langfuse values ship **blank** in `.env.example`. To enable
tracing, set all of these in `.env`:

- `TRACING_ENABLED=true`
- three generated secrets (`openssl rand -hex 32` each):
  `LANGFUSE_NEXTAUTH_SECRET`, `LANGFUSE_SALT`, `LANGFUSE_ENCRYPTION_KEY`
- a non-empty key pair (`pk-lf-...` / `sk-lf-...` by convention):
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`

The remaining Langfuse variables also ship blank in `.env.example`:
`LANGFUSE_CLICKHOUSE_PASSWORD` and `LANGFUSE_MINIO_ROOT_PASSWORD` fall back to
Compose's local defaults (`clickhouse` / `miniosecret`),
`LANGFUSE_INIT_ORG_ID` / `LANGFUSE_INIT_PROJECT_ID` fall back to
`insurance-claims` / `claims-assessment`, and `LANGFUSE_INIT_USER_EMAIL` /
`LANGFUSE_INIT_USER_PASSWORD` are optional for headless UI login on a fresh
volume (otherwise create a user in the UI on first visit). Then
`docker compose --profile tracing up -d` adds `langfuse-web` /
`langfuse-worker` / `clickhouse` / `minio` (after `langfuse-env-check` validates
the five required values) and opens the UI on `http://localhost:3000`. The
project is seeded with the `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` values
you set in `.env`, so there is no key-copying step. On an existing Postgres
volume, `initdb` will not re-run — see [`OBSERVABILITY.md`](OBSERVABILITY.md)
for the one-time `createdb` command, reading a trace, and a worked example of
diagnosing a wrong verdict.

**Prompt-injection classifier.** An advisory-only runtime classifier, **off by
default**. On this project's Portuguese corpus it is *not* recommended — the
pinned model is English-only and flags ~70% of real policy clauses. Kept as a
working reference for the pattern. Method and numbers:
[`PROMPT_INJECTION_CLASSIFIER.md`](PROMPT_INJECTION_CLASSIFIER.md).

**Pre-commit hooks.**

```bash
uv run pre-commit install
uv run pre-commit run --all-files   # check the current tree once
```

Runs lint, format and type checks and strips notebook output. See
[`../CONTRIBUTING.md`](../CONTRIBUTING.md).

**Jupyter kernel.** `./scripts/setup_dev_kernel.sh` registers a project-bound
kernel ("Insurance Claims (uv)") for the notebooks under `notebooks/`.

---

## 10. Inspect the parsed corpus without running the pipeline

To read the published parsing result — the 4,925-clause corpus and the LLM
caches behind it — without spending tokens or time:

```bash
make fetch-corpus-artifacts
```

An ~11.0 MB release asset, no `.env` needed. [`PARSING.md`](PARSING.md) has the
accuracy numbers this corpus was measured against. A later local `make parse`
reproduces it byte-identically except for `build/manifest.json`'s `built_at_utc`
timestamp.

---

## 11. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `api` / `worker` restart continuously right after `up` | The index files are missing. Run `make fetch-demo-artifacts && make build-index` on the host (or see §4 "Rebuilding from scratch (optional)"), then `docker compose up -d`. |
| `GET /ready` → 503, `vector_index` error | The `chunk` table has no embedded rows. Finish `make build-index` (the `embed-chunks` stage). |
| `make embed-chunks` hits `CUDA out of memory` on a 4 GB GPU | Lower `EMBEDDING_BATCH_SIZE` in `.env` (try `8` or `16` as a starting point — not yet benchmarked on the RTX 3050), or force CPU with `EMBEDDING_DEVICE=cpu` or `CUDA_VISIBLE_DEVICES="" make embed-chunks`. Adaptive backoff also halves the batch size automatically down to `1` and falls back to CPU when `EMBEDDING_DEVICE=auto`. |
| Network error or unavailable tag downloading `m3-embedding-cache-v1` / `m1-artifacts-v2` | Check network access to GitHub Releases and verify the pinned tag is reachable (`ARTIFACTS_RELEASE_TAG` in `scripts/fetch_embedding_cache.py` and `scripts/fetch_corpus_artifacts.py`), then retry `make fetch-demo-artifacts`. If a tag is unreachable or you are offline, run `make fetch-corpus-artifacts && make build-index` (if only the embedding cache failed) or `make parse` from raw PDFs (requires Tesseract and `LLM_*`) — see §4 "Rebuilding from scratch (optional)". |
| `FileNotFoundError` under `data/cache/clause_trees/` | An older corpus archive (`m1-artifacts-v1`) did not include clause trees or `build/chunks.*`. Re-run `make fetch-corpus-artifacts` (now pinned to `m1-artifacts-v2`), or run `make build-clause-tree` / `make parse` (requires Tesseract and `LLM_*`) to rebuild from raw PDFs. |
| Compose `LANGFUSE_*` interpolation error or `langfuse-env-check` fails | Current `compose.yaml` keeps Langfuse optional (`${VAR:-}`) so untraced runs never fail interpolation; update if on an older checkout using `${VAR:?...}`. When running with `--profile tracing`, `langfuse-env-check` fails until all five required keys (`LANGFUSE_NEXTAUTH_SECRET`, `LANGFUSE_SALT`, `LANGFUSE_ENCRYPTION_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`) are set in `.env` (see §9 and [`OBSERVABILITY.md`](OBSERVABILITY.md)). |
| Assessments always return `insufficient_information` | If `clarification_exhausted` is `true` and `context_sufficient` is `null`, the narrative omitted facts required by `intake` and hit the non-interactive clarification cap before retrieval ran (§8). Otherwise check `/ready`; if the index is fine, the retrieval pre-filter may be selecting nothing — see [`RETRIEVAL_NODE.md`](RETRIEVAL_NODE.md). |
| Many claims `failed` with a provider `429` | The pinned provider is rate-limiting a sustained run. Use a quieter route, or raise `ASSESSMENT_RETRY_BACKOFF_SECONDS` / `ASSESSMENT_MAX_RETRIES` in `.env` ([`END_TO_END_EVALUATION.md`](END_TO_END_EVALUATION.md), arm 3). |
| ~10% of a batch `failed` at intake | The fast model returned empty structured output on that route — a known robustness gap ([`PERFORMANCE.md`](PERFORMANCE.md), finding 6). A different fast route usually recovers them. |
| `make test-integration` hangs at `pending` | A Compose `worker` is draining the test queue. `docker compose stop worker` first. |
| `DATABASE_HOST: postgres` seems ignored | `DATABASE_URL` is set in `.env`. Clear it. |

---

## 12. Verify your setup

```bash
make check                                    # lint + format-check + typecheck + unit tests
docker compose stop worker && make test-integration   # DB-backed tests against Postgres + Redis
```

Retrieval quality is reproducible offline once the index is built:

```bash
make eval-retrieval-matrix    # regenerates the docs/RETRIEVAL_BENCHMARK.md table
```
