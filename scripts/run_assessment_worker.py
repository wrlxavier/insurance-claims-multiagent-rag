#!/usr/bin/env python3
"""Run the assessment worker pool -- ``make worker`` [M5-05].

The background half of the assessment API. ``POST /v1/assessments`` persists a
job and returns 202; this process drains the ``assessments`` Redis queue,
running each claim through the graph to the human checkpoint.

    make migrate            # the application schema, incl. `assessment_job`
    make setup-checkpointer # the checkpointer's own tables
    make serve              # the API (one shell)
    make worker             # the workers (another shell)

Concurrency is ``ASSESSMENT_WORKER_CONCURRENCY`` (code default 2;
``.env.example`` and ``compose.yaml`` ship 1). Keep it at 1 on 16 GB RAM
hosts or 4 GB VRAM GPUs -- ``api`` and each worker load the embedder and the
cross-encoder (~3.1 GB per process). See ``docs/ASYNC_PROCESSING.md``.
"""

from infrastructure.queue.worker import run_worker

if __name__ == "__main__":
    run_worker()
