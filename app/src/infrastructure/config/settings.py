"""This module contains the application settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal, Self
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from .enums import LlmProvider


class ObservabilitySettings(BaseSettings):
    """Settings used by runtime observability and logging concerns."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_env: str = Field(alias="APP_ENV", default="development")
    log_level: str = Field(alias="LOG_LEVEL", default="INFO")

    # [M5-06] `json` (one JSON object per line, to stdout -- the DoD shape) or
    # `text` (a human-readable line for a local `make serve`). Default `json`:
    # the deployed service is the common case, a developer opts out.
    log_format: Literal["json", "text"] = Field(alias="LOG_FORMAT", default="json")
    proxy_headers_enabled: bool = Field(alias="PROXY_HEADERS_ENABLED", default=True)
    forwarded_allow_ips: str = Field(
        alias="FORWARDED_ALLOW_IPS",
        default="127.0.0.1,::1",
    )

    langfuse_public_key: str = Field(alias="LANGFUSE_PUBLIC_KEY", default="")
    langfuse_secret_key: SecretStr = Field(
        alias="LANGFUSE_SECRET_KEY", default=SecretStr("")
    )
    # [M5-07] the self-hosted Langfuse from the compose `tracing` profile, not
    # Langfuse Cloud: this project ships the server it traces to, so the default
    # is the one `docker compose --profile tracing up -d` brings up.
    langfuse_host: str = Field(alias="LANGFUSE_HOST", default="http://localhost:3000")
    # [M5-07] opt-in switch (default False, matching `.env.example`). Separate
    # from the keys so tracing can be toggled without deleting credentials --
    # which is what makes "the service runs without it" testable rather than
    # merely claimed.
    tracing_enabled: bool = Field(alias="TRACING_ENABLED", default=False)

    @property
    def tracing_active(self) -> bool:
        """Whether tracing should actually run: switched on *and* credentialed.

        [M5-07]'s "optional via configuration" line, in one place. Keys without
        the flag, or the flag without keys, both mean no tracing -- the tracer
        degrades to a no-op rather than failing to start, so an unconfigured
        clone runs the whole flow with tracing simply absent.
        """
        return (
            self.tracing_enabled
            and bool(self.langfuse_public_key)
            and bool(self.langfuse_secret_key.get_secret_value())
        )

    @property
    def is_development(self) -> bool:
        """Return whether the current runtime should emit dev diagnostics."""
        return self.app_env.lower() in {"dev", "development", "local"}

    @property
    def trusted_proxy_hosts(self) -> tuple[str, ...]:
        """Return the configured trusted proxy IPs or CIDR ranges."""
        values = tuple(
            entry.strip()
            for entry in self.forwarded_allow_ips.split(",")
            if entry.strip()
        )
        return values or ("127.0.0.1", "::1")


def build_sqlalchemy_database_url(
    *,
    database_url: str | None,
    database_host: str | None,
    database_port: int | None,
    database_user: str | None,
    database_password: SecretStr | None,
    database_name: str | None,
) -> str:
    """Build a SQLAlchemy database URL from full or discrete database settings."""
    if database_url:
        return database_url

    missing_fields: list[str] = []

    if not database_host:
        missing_fields.append("DATABASE_HOST")
    if database_port is None:
        missing_fields.append("DATABASE_PORT")
    if not database_user:
        missing_fields.append("DATABASE_USER")
    if database_password is None:
        missing_fields.append("DATABASE_PASSWORD")
    if not database_name:
        missing_fields.append("DATABASE_NAME")

    if missing_fields:
        joined_missing_fields = ", ".join(missing_fields)
        raise ValueError(
            "Provide DATABASE_URL or all discrete database settings. "
            f"Missing: {joined_missing_fields}."
        )

    assert database_host is not None
    assert database_port is not None
    assert database_user is not None
    assert database_password is not None
    assert database_name is not None

    encoded_user = quote_plus(database_user)
    encoded_password = quote_plus(database_password.get_secret_value())
    return (
        "postgresql+psycopg://"
        f"{encoded_user}:{encoded_password}@"
        f"{database_host}:{database_port}/{database_name}"
    )


class DatabaseSettings(BaseSettings):
    """Database-only settings for tooling that should not require app secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Database settings
    database_url: str | None = Field(alias="DATABASE_URL", default=None)
    database_host: str | None = Field(alias="DATABASE_HOST", default=None)
    database_port: int | None = Field(alias="DATABASE_PORT", default=None)
    database_user: str | None = Field(alias="DATABASE_USER", default=None)
    database_password: SecretStr | None = Field(alias="DATABASE_PASSWORD", default=None)
    database_name: str | None = Field(alias="DATABASE_NAME", default=None)

    @model_validator(mode="after")
    def validate_database_configuration(self) -> Self:
        """Require either a full database URL or all discrete database fields."""
        build_sqlalchemy_database_url(
            database_url=self.database_url,
            database_host=self.database_host,
            database_port=self.database_port,
            database_user=self.database_user,
            database_password=self.database_password,
            database_name=self.database_name,
        )
        return self

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return the SQLAlchemy-compatible database URL."""
        return build_sqlalchemy_database_url(
            database_url=self.database_url,
            database_host=self.database_host,
            database_port=self.database_port,
            database_user=self.database_user,
            database_password=self.database_password,
            database_name=self.database_name,
        )


class LlmSettings(BaseSettings):
    """Settings used by LLMs and RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # LLM settings
    llm_provider: LlmProvider = Field(alias="LLM_PROVIDER")
    llm_base_url: str | None = Field(alias="LLM_BASE_URL", default=None)
    llm_api_key: SecretStr = Field(alias="LLM_API_KEY")
    llm_model_fast: str = Field(alias="LLM_MODEL_FAST")
    llm_model_reasoning: str = Field(alias="LLM_MODEL_REASONING")
    llm_model_vision: str | None = Field(alias="LLM_MODEL_VISION", default=None)

    # No pin by default -- an OpenRouter-style gateway routes to whatever
    # backend serves the configured model on its own. A pin (and disabling
    # fallback) only makes sense for a *specific* model on a *specific*
    # gateway, so it must not be a code default: the model is a developer
    # choice ([LLM_MODEL_VISION]), and a stale pin validated for a different
    # model silently 404s or misroutes it. See docs/GETTING_STARTED.md for
    # the pin this project's own bundled model was validated against.
    llm_vision_provider_order: list[str] = Field(
        alias="LLM_VISION_PROVIDER_ORDER", default_factory=list
    )
    # None (unset) omits `provider.allow_fallbacks` from the request entirely,
    # leaving the gateway's own default routing in place -- same rationale as
    # the pin above. Forwarding a concrete `False` by default (this field's
    # old type) telling OpenRouter never to fall back to another endpoint,
    # which starves routing for a model that only serves through a fallback
    # path, regardless of what model is actually configured.
    llm_vision_allow_fallbacks: bool | None = Field(
        alias="LLM_VISION_ALLOW_FALLBACKS", default=None
    )

    # No pin by default -- same rationale as the vision pin above: the
    # reasoning model is a developer choice, so a route validated for one
    # model must not silently apply to whatever model is actually
    # configured. See docs/GETTING_STARTED.md for the pin this project's own
    # bundled model was validated against.
    llm_reasoning_provider_order: list[str] = Field(
        alias="LLM_REASONING_PROVIDER_ORDER", default_factory=list
    )
    # None (unset) by default -- see the vision field's comment above; same
    # rationale and the same bug it fixes.
    llm_reasoning_allow_fallbacks: bool | None = Field(
        alias="LLM_REASONING_ALLOW_FALLBACKS", default=None
    )

    # No pin by default -- same rationale as the pins above. See
    # docs/GETTING_STARTED.md for the pin this project's own bundled model
    # was validated against.
    llm_fast_provider_order: list[str] = Field(
        alias="LLM_FAST_PROVIDER_ORDER", default_factory=list
    )
    # None (unset) by default -- see the vision field's comment above; same
    # rationale and the same bug it fixes.
    llm_fast_allow_fallbacks: bool | None = Field(
        alias="LLM_FAST_ALLOW_FALLBACKS", default=None
    )

    # No default price: a list price is only meaningful for a specific model
    # on a specific route, and the app does not query OpenRouter or OpenAI
    # billing APIs automatically. Blank/unset values default to 0.0, so cost
    # reporting computes as $0.00 even when real tokens are consumed -- set
    # these to your chosen model/route's list prices (see
    # docs/GETTING_STARTED.md §3 for background).
    llm_vision_input_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_VISION_INPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )
    llm_vision_output_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_VISION_OUTPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )

    # [M5-07] registers these two pairs with Langfuse as model definitions, so
    # the trace UI can price a generation for a model served under a name
    # Langfuse has never seen. No default price -- same rationale as the
    # vision prices above: a list price is only valid for one model on one
    # route, and the app does not query OpenRouter or OpenAI billing APIs
    # automatically. Blank/unset values default to 0.0, so cost reporting and
    # the Langfuse trace UI compute as $0.00 even when real tokens are
    # consumed. [M5-10] owns the measured cost per assessment;
    # `scripts/eval_performance.py` emits a warning when tokens are consumed
    # with 0.0 pricing. See docs/GETTING_STARTED.md §3 for the benchmarked
    # fast/reasoning example prices.
    llm_fast_input_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_FAST_INPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )
    llm_fast_output_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_FAST_OUTPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )
    llm_reasoning_input_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_REASONING_INPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )
    llm_reasoning_output_cost_per_1m_tokens_usd: float = Field(
        alias="LLM_REASONING_OUTPUT_COST_PER_1M_TOKENS_USD", default=0.0
    )

    # No pin by default -- same rationale as the pins above. See
    # docs/GETTING_STARTED.md for the pin this project's own bundled model
    # was validated against.
    llm_classification_provider_order: list[str] = Field(
        alias="LLM_CLASSIFICATION_PROVIDER_ORDER", default_factory=list
    )
    # None (unset) by default -- see the vision field's comment above; same
    # rationale and the same bug it fixes.
    llm_classification_allow_fallbacks: bool | None = Field(
        alias="LLM_CLASSIFICATION_ALLOW_FALLBACKS", default=None
    )

    # Empirically: concurrency past ~5-10 workers gave diminishing/negative
    # returns (higher structured-output failure rate under load) -- see the
    # M1-05b PR discussion. Raised to the top of that range for M1-08b now
    # that classify_and_enrich_clauses retries a transient failure (3
    # attempts, 5s apart) instead of eating it silently -- the retry
    # absorbs the risk that kept concurrency capped before.
    llm_classification_max_workers: int = Field(
        alias="LLM_CLASSIFICATION_MAX_WORKERS", default=10
    )

    # RAG settings
    embedding_model: str = Field(alias="EMBEDDING_MODEL")
    reranker_model: str = Field(alias="RERANKER_MODEL")

    # [M5-08 Appendix] the optional runtime prompt-injection classifier -- the
    # off switch, separate from the model choice, mirrors
    # ObservabilitySettings.tracing_enabled: opt-in (default False) because
    # this is an advisory defense-in-depth layer, not the containment this
    # project actually relies on ([M5-08]).
    # See infrastructure.graph.context.InjectionClassifierPort.
    prompt_injection_classifier_enabled: bool = Field(
        alias="PROMPT_INJECTION_CLASSIFIER_ENABLED", default=False
    )
    # Pinned to an exact Hub revision in code
    # (infrastructure.guardrails.classifier_config); this key is the
    # human-facing name, cross-checked against that pin by a test -- same
    # pattern as EMBEDDING_MODEL / RERANKER_MODEL above.
    prompt_injection_classifier_model: str = Field(
        alias="PROMPT_INJECTION_CLASSIFIER_MODEL",
        default="protectai/deberta-v3-base-prompt-injection-v2",
    )
    # The classifier's own "INJECTION" score at or above which a span is
    # flagged. A deployment knob, unlike the model/revision pin above: it
    # trades false positives against detection rate without changing which
    # model produced the score. See docs/PROMPT_INJECTION_CLASSIFIER.md.
    prompt_injection_classifier_threshold: float = Field(
        alias="PROMPT_INJECTION_CLASSIFIER_THRESHOLD", default=0.5
    )


class ParsingSettings(BaseSettings):
    """Settings used by the text-extraction pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    low_char_page_threshold: int = Field(
        alias="EXTRACTION_LOW_CHAR_PAGE_THRESHOLD", default=40
    )
    ocr_dpi: int = Field(alias="OCR_DPI", default=150)
    clause_tree_orphan_ratio_threshold: float = Field(
        alias="CLAUSE_TREE_ORPHAN_RATIO_THRESHOLD", default=0.15
    )
    clause_max_page_span: int = Field(alias="CLAUSE_TREE_MAX_PAGE_SPAN", default=10)
    clause_max_char_count: int = Field(
        alias="CLAUSE_TREE_MAX_CHAR_COUNT", default=15000
    )


class ChunkingSettings(BaseSettings):
    """Settings used by [M3-01] clause-aware chunking."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Real-corpus evidence (4925 clauses / 30 docs, build/parsed_clauses.jsonl):
    # p25=102, p50=290 chars; 1066 clauses sit under 80 chars.
    chunk_min_char_count: int = Field(alias="CHUNK_MIN_CHAR_COUNT", default=150)

    # p75=915, p90=2143 -- a consistent split-piece size between the two.
    chunk_target_char_count: int = Field(alias="CHUNK_TARGET_CHAR_COUNT", default=1800)

    # 332/4925 clauses sit over 3000 chars -- the split rule engages for
    # exactly that evidenced tail.
    chunk_max_char_count: int = Field(alias="CHUNK_MAX_CHAR_COUNT", default=3000)

    # ~15-20% of target_char_count, a conventional RAG overlap ratio; only
    # engaged by the last-resort sliding-window rule (35/4925 clauses over
    # 8000 chars in the real corpus).
    chunk_sliding_window_overlap_chars: int = Field(
        alias="CHUNK_SLIDING_WINDOW_OVERLAP_CHARS", default=300
    )


class EmbeddingSettings(BaseSettings):
    """Settings used by the [M3-02] embedding pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Chunks handed to the embedder (and committed) per batch by
    # `make embed-chunks`. A pure throughput / memory lever -- no effect on the
    # stored vectors, and deliberately excluded from
    # embedding_config.config_fingerprint(). Classified as a `.env` knob (not a
    # code constant) per the [M1-09] per-constant table in docs/EMBEDDINGS.md --
    # the direct analog of LLM_CLASSIFICATION_MAX_WORKERS. 64 is the module
    # default in infrastructure.rag.embedding_pipeline.
    embedding_batch_size: int = Field(alias="EMBEDDING_BATCH_SIZE", default=64)

    # Torch device used by `make embed-chunks`: "auto" (CUDA if available, else
    # CPU, with CPU fallback if CUDA OOM persists at batch_size=1), "cpu", or
    # "cuda" (no silent CPU fallback). Like EMBEDDING_BATCH_SIZE, this is a pure
    # operational lever with no effect on the stored vectors and is deliberately
    # excluded from embedding_config.config_fingerprint() per [M1-09].
    embedding_device: Literal["auto", "cpu", "cuda"] = Field(
        alias="EMBEDDING_DEVICE", default="auto"
    )


class QueueSettings(BaseSettings):
    """Settings for the [M5-05] asynchronous-processing queue.

    ``assessment_worker_concurrency`` is the DoD's configurable parallelism bound:
    each RQ worker runs one assessment at a time, so N workers == N concurrent
    graph runs against the LLM provider. It is the direct analog of
    ``LLM_CLASSIFICATION_MAX_WORKERS`` -- an operator knob, tuned to the
    provider's tolerance (and to VRAM: on the 4 GB-VRAM dev box, keep it at 1 --
    see ``docs/ASYNC_PROCESSING.md``).

    ``assessment_max_retries`` is the total attempt budget (initial try +
    retries) a job gets on *transient* failures; ``assessment_retry_backoff_seconds``
    is the wait before each retry (RQ's ``Retry(interval=...)``). Real errors are
    not retried at all.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    redis_url: str = Field(alias="REDIS_URL", default="redis://localhost:6379/0")
    test_redis_url: str | None = Field(alias="TEST_REDIS_URL", default=None)

    assessment_worker_concurrency: int = Field(
        alias="ASSESSMENT_WORKER_CONCURRENCY", default=2, gt=0
    )
    assessment_max_retries: int = Field(alias="ASSESSMENT_MAX_RETRIES", default=3, gt=0)
    assessment_retry_backoff_seconds: list[int] = Field(
        alias="ASSESSMENT_RETRY_BACKOFF_SECONDS",
        default_factory=lambda: [30, 120, 300],
    )
    assessment_job_timeout_seconds: int = Field(
        alias="ASSESSMENT_JOB_TIMEOUT_SECONDS", default=1800, gt=0
    )

    @property
    def rq_retry_intervals(self) -> list[int]:
        """The per-retry wait list, padded/truncated to ``assessment_max_retries - 1``.

        RQ needs one interval per retry (attempts beyond the first). A shorter
        list repeats its last value; a longer one is truncated.
        """
        retries = max(self.assessment_max_retries - 1, 0)
        backoff = self.assessment_retry_backoff_seconds or [30]
        return [backoff[min(i, len(backoff) - 1)] for i in range(retries)]


class Settings(DatabaseSettings, LlmSettings):
    """Application settings loaded from environment variables."""

    # Logging
    log_level: str = Field(alias="LOG_LEVEL", default="INFO")


@lru_cache
def get_observability_settings() -> ObservabilitySettings:
    """Get cached runtime settings used by logging and diagnostics."""
    return ObservabilitySettings()


@lru_cache
def get_database_settings() -> DatabaseSettings:
    """Get cached database-only settings.

    Separate from ``get_settings`` so database tooling -- Alembic, the
    integration-test path -- does not require the LLM credentials the full
    ``Settings`` object demands.
    """
    return DatabaseSettings()


@lru_cache
def get_llm_settings() -> LlmSettings:
    """Get cached runtime settings used by LLMs and RAG."""
    return LlmSettings()


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


@lru_cache
def get_queue_settings() -> QueueSettings:
    """Get cached settings for the asynchronous-processing queue."""
    return QueueSettings()


@lru_cache
def get_parsing_settings() -> ParsingSettings:
    """Get cached settings used by the text-extraction pipeline."""
    return ParsingSettings()


@lru_cache
def get_chunking_settings() -> ChunkingSettings:
    """Get cached settings used by clause-aware chunking."""
    return ChunkingSettings()


@lru_cache
def get_embedding_settings() -> EmbeddingSettings:
    """Get cached settings used by the embedding pipeline."""
    return EmbeddingSettings()
