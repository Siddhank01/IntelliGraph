# Document ingestion, conversation memory, and Jina embeddings

Neo4j Aura stores document metadata, chunks, embeddings, ingestion jobs, and
shared Jina/Groq rate-limit reservations. PostgreSQL stores conversation
messages. Original uploads are stored under `STORAGE_ROOT`.
The API returns a job ID immediately. Poll `GET /v1/ingestions/{job_id}` for its
current stage, and use `POST /v1/ingestions/{job_id}/resume` after a paused or
interrupted job.

## Persistent conversations

The API creates a conversation automatically when `POST /v1/query` is called
without a `conversation_id`; its response includes the stable ID. Send that ID
with later queries to continue the same conversation. Existing clients may
continue omitting it, but each such request starts a new conversation. Create
an empty conversation with `POST /v1/conversations` and retrieve its messages
and citations with `GET /v1/conversations/{conversation_id}`.

The API applies additive SQL migrations at startup. The migration adds
`conversations`, `conversation_messages`, and a schema-version table; it does
not modify or delete existing document tables, Neo4j sources, vectors, or
indexes. Existing legacy chat records in Neo4j are left untouched and are not
used as conversation history. The Compose setup uses the persistent
`postgres_data` volume. Set `POSTGRES_PASSWORD` to a URL-safe secret in the
backend's untracked `.env` file before starting Compose; do not commit it. For
an API running outside Compose, set `CONVERSATION_DATABASE_URL` to a PostgreSQL
connection string reachable from that host.

Only the last two complete question/answer turns are included by default.
`CONVERSATION_HISTORY_MAX_TURNS` can be set from 0 to 8, and
`CONVERSATION_HISTORY_MAX_TOKENS` controls the history budget (default 1000).
Whole turns that do not fit are omitted rather than truncated. Startup validates
that the history budget does not exceed `GROQ_MAX_PROMPT_TOKENS`; the combined
history, current question, source passages, and maximum completion still pass
through the existing prompt limits and shared Groq token reservation.
Conversation history is not embedded or written to Neo4j. A follow-up question
with a reference such as “them” adds the bounded prior user questions to the
current retrieval text and makes exactly one normal Jina query-embedding call.
Prior assistant answers help resolve references but are not factual evidence
or citations. Each answer cites only sources retrieved for that request.

## Grounded answers

Queries retrieve relevant chunks and send them to the configured Groq chat
model (`GROQ_CHAT_MODEL`, default `openai/gpt-oss-20b`). The model generates
the answer and selects source IDs; the API maps those IDs to document and page
references and returns only the answer and citations. Source passages are used
as model context, not included as answer text or returned as citation excerpts.
Retrieved passages remain whole, are considered in vector-ranking order, and
duplicate normalized passages are removed before packing within the prompt
token budget.

## Groq rate limits

Groq documents RPM as requests per minute and TPM as tokens per minute. Its
[published GPT-OSS-20B Developer-plan limits](https://console.groq.com/docs/rate-limits)
are 30 RPM, 1,000 requests per day, 8,000 TPM, and 200,000 tokens per day.
The [account Limits page](https://console.groq.com/settings/limits) is
authoritative for the current organization quota; verify it after plan or model
changes. Groq's
[supported-model list](https://console.groq.com/docs/models) describes model
availability and context/output limits.
Groq applies limits at the organization level, so other applications sharing
the organization can consume capacity outside this service.

This service initially uses a 60-second rolling window and a 20% safety margin:
24 RPM and 6,400 TPM. Both are shared across API processes through transactional
reservations in Neo4j, the application's existing shared store. Each admitted
request reserves a conservative prompt-token estimate plus the maximum
completion tokens. Reservations are reconciled to Groq's total usage when
provided; crashed requests release concurrency after their lease expires and
their quota reservation expires with the rolling window.

Configure these values in the backend environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-20b` | Groq model ID; confirm it is available to the organization. |
| `GROQ_PROVIDER_RPM` | `30` | Provider request-per-minute limit used by this limiter. |
| `GROQ_PROVIDER_TPM` | `8000` | Provider total-token-per-minute limit used by this limiter. |
| `GROQ_RPM_SAFETY_MARGIN_PERCENT` | `20` | Percent reserved below provider RPM; internal budget defaults to 24. |
| `GROQ_TPM_SAFETY_MARGIN_PERCENT` | `20` | Percent reserved below provider TPM; internal budget defaults to 6,400. |
| `GROQ_RATE_WINDOW_SECONDS` | `60` | Shared rolling request/token accounting window. |
| `GROQ_MAX_PROMPT_TOKENS` | `4500` | Maximum conservative estimate for system, question, and complete source passages. |
| `GROQ_MAX_COMPLETION_TOKENS` | `1024` | Maximum answer size; prompt plus output must fit the internal TPM budget. |
| `QUERY_TIMEOUT_SECONDS` | `60` | Per-request Groq client timeout. |
| `GROQ_MAX_CONTEXT_SOURCES` | `5` | Maximum number of unique ranked passages considered. |
| `GROQ_MAX_CONCURRENT_REQUESTS` | `4` | Shared cap on active Groq requests. |
| `GROQ_MAX_QUEUED_REQUESTS` | `16` | Shared cap on waiting requests; excess requests receive a retryable response. |
| `GROQ_QUEUE_WAIT_TIMEOUT_SECONDS` | `10` | Maximum time spent waiting for admission. |
| `GROQ_RESERVATION_LEASE_SECONDS` | `120` | Crash recovery for active-request concurrency reservations. |
| `GROQ_MAX_RETRIES` | `1` | Additional retry attempts for provider 429 responses only. |
| `GROQ_RETRY_BASE_SECONDS` | `0.5` | Exponential-backoff base when no provider retry delay is supplied. |
| `GROQ_RETRY_MAX_WAIT_SECONDS` | `5` | Maximum delay the service will wait before a retry; longer provider delays are returned to the caller. |

Change the provider limits and safety margins together when account quotas
change. Startup validation ensures the configured prompt and completion
maximums fit the internal TPM budget. The token estimate uses UTF-8 prompt size
conservatively; full source passages are ranked and skipped if they do not fit,
never silently truncated. The OpenAI client has automatic retries disabled.
For 429 responses, the service honors `Retry-After`, then applicable documented
reset headers, and otherwise uses bounded exponential backoff with jitter.
If the provider's requested wait is longer than the configured maximum, the API
returns a retryable response with `Retry-After` instead of retrying early.
The async Groq call and queue/backoff waits honor request cancellation; an
in-flight call is also bounded by `QUERY_TIMEOUT_SECONDS`. Use
`GROQ_MAX_COMPLETION_TOKENS` for the output cap; the legacy
`QUERY_MAX_TOKENS` setting no longer controls Groq output.

This limiter enforces RPM and TPM; Groq may also enforce daily RPD/TPD quotas
and other account-level limits. Those may still result in a handled 429. Quota
used by other apps or users sharing the Groq organization is outside this
service's visibility, so rate-limit errors cannot be prevented in every case.
Logs include safe counts, queue timing, latency, retries, and error categories,
never API keys, prompts, questions, or document content.

If `JINA_API_KEY` is missing, ingestion pauses with a configuration message
instead of permanently failing. Configure the key in the backend environment,
restart the API, then resume the paused job from the document list.

## Jina configuration

The default model is `jina-embeddings-v5-text-small` with 1024 dimensions.
Document chunks use `retrieval.passage`; questions use `retrieval.query`. Both
use the same configured model, dimensions, and normalized float vectors.
Requests explicitly disable provider-side truncation. Inputs exceeding the
configured UTF-8 byte limit fail instead of being silently truncated.

Configure these values in the backend environment. Never place the API key in
frontend configuration or logs.

| Variable | Default | Meaning |
| --- | --- | --- |
| `JINA_API_KEY` | unset | Required backend-only Jina credential. |
| `JINA_EMBEDDING_MODEL` | `jina-embeddings-v5-text-small` | Shared query/document model. Confirm account access and applicable production licensing before use. |
| `JINA_EMBEDDING_DIMENSION` | `1024` | Vector and Neo4j index dimension. |
| `JINA_EMBEDDING_MAX_RPM` | `100` | Verified account request limit; update if the dashboard quota changes. |
| `JINA_EMBEDDING_MAX_TPM` | `100000` | Verified account token limit; update if the dashboard quota changes. |
| `JINA_EMBEDDING_TOKEN_BUDGET_PER_MINUTE` | `90000` | Internal budget leaving a 10% margin below the configured TPM limit. |
| `JINA_EMBEDDING_MAX_INPUT_BYTES` | `6000` | Maximum UTF-8 bytes accepted for one input; oversized inputs are rejected. |
| `EMBEDDING_BATCH_SIZE` | `64` | Preferred batch size; actual batches are also constrained by estimated token counts. |
| `EMBEDDING_MAX_BATCH_SIZE` | `128` | Local safety cap; token budget and input limits can make batches smaller. |
| `EMBEDDING_MAX_RETRIES` | `5` | Maximum retries for rate limits and temporary failures. |
| `PDF_CHUNK_SIZE_BYTES` | `4000` | UTF-8 byte target for extracted text chunks. |
| `PDF_CHUNK_OVERLAP_BYTES` | `600` | UTF-8 byte overlap between chunks. |
| `PDF_MAX_PAGES` | `150` | Maximum number of pages in one PDF. |
| `PDF_MAX_CHUNKS` | `200` | Maximum number of chunks in one document. |
| `PDF_OCR_DPI` | `280` | Resolution for scanned-page OCR. |

The configured 100 RPM / 100,000 TPM values match the verified account quota;
confirm or update them if the dashboard changes. The shared limiter stores
rolling-window reservations in Neo4j, so all API and worker processes using
that database coordinate against the same configured limits. Provider `429`
responses honor `Retry-After` when supplied and use exponential backoff with
jitter.

Token estimation is local and conservative (UTF-8 byte length plus a small
task overhead); there are no per-page remote tokenizer requests. Inputs are
packed up to 64 per call, constrained by the 90,000-token rolling budget and
the per-input model context. The Jina request uses `truncate: false`.
Completed batches are persisted immediately, duplicate input text is embedded
once per operation, and resumed jobs request only chunks without the active
model's vector. Logs contain stage timing and counts, not document text or
credentials.

## Migrating existing vectors

Changing the configured model or dimension creates a distinct vector property
and index. The old index and vector properties are not dropped. Startup
validates that the expected active Jina index is online and has the configured
dimension. Retrieval refuses to run while any processed document still has
chunks without a matching Jina model, dimension, and vector.

Before switching an existing installation to Jina-only retrieval:

1. Back up Neo4j Aura and the `STORAGE_ROOT` files using the normal operational
   backup process. Do not reset the database or delete stored vectors.
2. Set `JINA_API_KEY`, the desired `JINA_EMBEDDING_MODEL`, its matching
   `JINA_EMBEDDING_DIMENSION`, and both quota values from the Jina dashboard.
3. Start the backend. It creates or validates the model-specific Jina index;
   an incompatible index is reported as an error rather than replaced.
4. For each existing processed document, submit
   `POST /v1/documents/{document_id}/reindex` and wait for its ingestion job to
   complete. Reindexing reads the original stored file and persists Jina
   vectors batch by batch. Existing model vectors are retained.
5. Query retrieval becomes available after every processed document passes
   the Jina model/dimension/vector check. If backfill is interrupted, resume
   the corresponding job; already persisted Jina batches are not regenerated.

Retain the Neo4j backup and legacy vector properties until Jina retrieval has
been verified in the target environment. Rollback consists of restoring the
previous configuration and code against the preserved data; do not remove old
indexes as part of this migration.

## PDF extraction

PDF processing extracts native page text first and applies OCR only to pages
without sufficient native text. OCR resolution is configurable from 250 to
300 DPI. Text normalization, conservative repeated-header/footer removal,
whitespace preservation for tables, page numbers, and detected section
headings are retained in chunk metadata. Empty pages are ignored, and OCR or
text-extraction failures do not produce completed documents with missing
embeddings.
