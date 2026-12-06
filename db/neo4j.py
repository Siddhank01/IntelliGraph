"""Neo4j repository for application metadata and graph data."""

import logging
import re
import ssl
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import certifi
from neo4j import GraphDatabase

from services.groq_rate_limiter import GroqLimiterUnavailableError

logger = logging.getLogger(__name__)
EMBEDDING_RATE_LIMITER_NAME = "jina_embeddings"
GROQ_RATE_LIMITER_NAME = "groq_answers"


class Neo4jGraph:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.driver: Any = None
        self.session: Any = None
        self.embedding_dimensions = 1024
        self.embedding_model = "jina-embeddings-v5-text-small"
        self.embedding_property = "embedding_jina_embeddings_v5_text_small_1024"
        self.embedding_index = (
            "chunkEmbeddingIndex_jina_embeddings_v5_text_small_1024"
        )

    def connect(self) -> None:
        driver_uri = self.uri
        driver_config: dict[str, Any] = {}
        if self.uri.startswith(("neo4j+s://", "bolt+s://")):
            driver_uri = self.uri.replace("+s://", "://", 1)
            driver_config = {
                "encrypted": True,
                "ssl_context": ssl.create_default_context(cafile=certifi.where()),
            }
        self.driver = GraphDatabase.driver(
            driver_uri,
            auth=(self.user, self.password),
            **driver_config,
        )
        try:
            self.driver.verify_connectivity()
            self.session = self.driver.session(database=self.database)
        except Exception:
            self.close()
            raise
        logger.info("Neo4j connected")

    def close(self) -> None:
        if self.session:
            self.session.close()
            self.session = None
        if self.driver:
            self.driver.close()
            self.driver = None

    def run(self, query: str, parameters: Optional[dict[str, Any]] = None) -> list[Any]:
        if not self.driver:
            raise RuntimeError("Neo4j is unavailable")
        with self.driver.session(database=self.database) as session:
            return list(session.run(query, parameters or {}))

    def initialize_schema(
        self,
        embedding_dimensions: int,
        embedding_model: str = "jina-embeddings-v5-text-small",
    ) -> None:
        self.embedding_dimensions = embedding_dimensions
        self.embedding_model = embedding_model
        model_key = re.sub(r"[^a-zA-Z0-9_]", "_", embedding_model.lower())
        self.embedding_property = f"embedding_{model_key}_{embedding_dimensions}"
        self.embedding_index = f"chunkEmbeddingIndex_{model_key}_{embedding_dimensions}"
        if not re.fullmatch(r"[a-zA-Z0-9_]+", self.embedding_property):
            raise ValueError("Invalid embedding property name")
        self.run("MERGE (:Migration {name:'neo4j_only_v1'})")
        self.run("CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
                 "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE")
        self.run("CREATE CONSTRAINT embedding_limiter_name_unique IF NOT EXISTS "
                 "FOR (l:EmbeddingRateLimiter) REQUIRE l.name IS UNIQUE")
        self.run("CREATE CONSTRAINT groq_limiter_name_unique IF NOT EXISTS "
                 "FOR (l:GroqRateLimiter) REQUIRE l.name IS UNIQUE")
        self.run("CREATE CONSTRAINT groq_reservation_id_unique IF NOT EXISTS "
                 "FOR (r:GroqRequestReservation) REQUIRE r.id IS UNIQUE")
        self.run("CREATE CONSTRAINT embedding_batch_id_unique IF NOT EXISTS "
                 "FOR (b:EmbeddingBatch) REQUIRE b.id IS UNIQUE")
        self.run(
            f"CREATE VECTOR INDEX {self.embedding_index} IF NOT EXISTS "
            f"FOR (c:Chunk) ON (c.{self.embedding_property}) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {embedding_dimensions}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        self.run("CALL db.awaitIndexes(300)")
        self._validate_embedding_index()

    def _validate_embedding_index(
        self, indexes: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        if indexes is None:
            indexes = self.run(
                """
                SHOW INDEXES YIELD name, type, state, options, properties
                RETURN name, type, state, options, properties
                """
            )
        index = next(
            (row for row in indexes if row.get("name") == self.embedding_index),
            None,
        )
        if index is None or index.get("type") != "VECTOR":
            raise RuntimeError(
                f"Expected Jina vector index '{self.embedding_index}' is missing"
            )
        if index.get("state") != "ONLINE":
            raise RuntimeError(
                f"Jina vector index '{self.embedding_index}' is not ONLINE"
            )
        options = index.get("options") or {}
        dimensions = (
            options.get("indexConfig", {}).get("vector.dimensions")
        )
        if dimensions is None or int(dimensions) != self.embedding_dimensions:
            raise RuntimeError(
                f"Jina vector index '{self.embedding_index}' must have "
                f"{self.embedding_dimensions} dimensions"
            )
        properties = index.get("properties")
        if properties is not None and list(properties) != [self.embedding_property]:
            raise RuntimeError(
                f"Jina vector index '{self.embedding_index}' uses an unexpected property"
            )
        return index

    def create_document(
        self,
        storage_key: str,
        original_filename: str,
        file_type: str,
        file_size_bytes: int,
        num_pages: int,
        ocr_status: Optional[str],
        job_id: str,
    ) -> int:
        rows = self.run(
            """
            MERGE (counter:Counter {name:'Document'})
            ON CREATE SET counter.next_id=1
            WITH counter, coalesce(counter.next_id, 1) AS next_id
            SET counter.next_id=next_id+1
            CREATE (d:Document {
                id:next_id,
                storage_key:$storage_key,
                original_filename:$filename,
                file_type:$file_type,
                file_size_bytes:$file_size,
                num_pages:$num_pages,
                status:'uploaded',
                processing_stage:'uploaded',
                ocr_status:$ocr_status,
                error_message:null,
                lease_token:null,
                lease_until:null,
                created_at:datetime(),
                updated_at:datetime()
            })
            CREATE (j:IngestionJob {
                id:$job_id,
                kind:'ingest',
                status:'pending',
                stage:'uploaded',
                progress:null,
                error_message:null,
                lease_token:null,
                lease_until:null,
                created_at:datetime(),
                updated_at:datetime()
            })
            MERGE (j)-[:FOR_DOCUMENT]->(d)
            RETURN d.id AS document_id
            """,
            {
                "storage_key": storage_key,
                "filename": original_filename,
                "file_type": file_type,
                "file_size": file_size_bytes,
                "num_pages": num_pages,
                "ocr_status": ocr_status,
                "job_id": job_id,
            },
        )
        return int(rows[0]["document_id"])

    def create_reindex_job(self, document_id: int) -> Optional[str]:
        job_id = str(uuid.uuid4())
        rows = self.run(
            """
            MATCH (d:Document {id:$document_id})
            SET d.reindex_lock_sequence=coalesce(d.reindex_lock_sequence, 0)+1
            WITH d
            WHERE d.status='processed'
                AND NOT EXISTS {
                    MATCH (active:IngestionJob)-[:FOR_DOCUMENT]->(d)
                    WHERE active.status IN ['pending','processing']
                }
            CREATE (j:IngestionJob {
                id:$job_id,
                kind:'reindex',
                status:'pending',
                stage:'uploaded',
                progress:null,
                error_message:null,
                lease_token:null,
                lease_until:null,
                created_at:datetime(),
                updated_at:datetime()
            })
            MERGE (j)-[:FOR_DOCUMENT]->(d)
            RETURN j.id AS job_id
            """,
            {"document_id": document_id, "job_id": job_id},
        )
        return str(rows[0]["job_id"]) if rows else None

    def claim_ingestion_job(self, job_id: str, lease_token: str) -> bool:
        rows = self.run(
            """
            MATCH (j:IngestionJob {id:$job_id})-[:FOR_DOCUMENT]->(d:Document)
            WHERE j.status IN ['pending','paused','failed']
                OR (j.status='processing' AND
                    (j.lease_until IS NULL OR j.lease_until < datetime()))
            SET j.status='processing', j.stage='resuming', j.progress=null,
                j.lease_token=$lease_token,
                j.lease_until=datetime()+duration({seconds:120}),
                j.updated_at=datetime(),
                d.status='processing', d.processing_stage='resuming',
                d.updated_at=datetime()
            RETURN j.id AS job_id
            """,
            {"job_id": job_id, "lease_token": lease_token},
        )
        return bool(rows)

    def renew_ingestion_lease(self, job_id: str, lease_token: str) -> bool:
        rows = self.run(
            """
            MATCH (j:IngestionJob {id:$job_id, lease_token:$lease_token})
            SET j.lease_until=datetime()+duration({seconds:120}),
                j.updated_at=datetime()
            RETURN j.id AS job_id
            """,
            {"job_id": job_id, "lease_token": lease_token},
        )
        return bool(rows)

    def recover_expired_ingestion_jobs(self) -> int:
        message = (
            "The ingestion worker stopped before this job completed. "
            "Restore required services, then resume the job."
        )
        rows = self.run(
            """
            MATCH (j:IngestionJob)-[:FOR_DOCUMENT]->(d:Document)
            WHERE j.status='processing'
                AND (j.lease_until IS NULL OR j.lease_until < datetime())
            SET j.status='paused', j.stage='paused_worker_interrupted',
                j.progress=null, j.error_message=$error_message,
                j.lease_token=null, j.lease_until=null, j.updated_at=datetime(),
                d.status='paused', d.processing_stage='paused_worker_interrupted',
                d.error_message=$error_message, d.updated_at=datetime()
            RETURN count(j) AS recovered_count
            """,
            {"error_message": message},
        )
        return int(rows[0]["recovered_count"]) if rows else 0

    def set_ingestion_stage(
        self,
        document_id: int,
        job_id: str,
        stage: str,
        status: str = "processing",
        lease_token: Optional[str] = None,
    ) -> None:
        self.run(
            """
            MATCH (j:IngestionJob {id:$job_id})-[:FOR_DOCUMENT]->(d:Document {id:$document_id})
            WHERE $lease_token IS NULL OR j.lease_token=$lease_token
            SET d.status=$document_status, d.processing_stage=$stage,
                d.updated_at=datetime(),
                j.status=$job_status, j.stage=$stage, j.progress=null,
                j.lease_until=datetime()+duration({seconds:120}),
                j.error_message=null, j.updated_at=datetime()
            """,
            {
                "document_id": document_id,
                "job_id": job_id,
                "stage": stage,
                "document_status": "uploaded" if stage == "uploaded" else status,
                "job_status": "pending" if stage == "uploaded" else status,
                "lease_token": lease_token,
            },
        )

    def upsert_pending_chunks(
        self,
        document_id: int,
        chunks: list[dict[str, Any]],
        job_id: str,
        lease_token: str,
    ) -> None:
        records = [
            {
                **chunk,
                "chunk_id": f"{document_id}:{chunk['chunk_index']}",
                "section_heading": chunk.get("section_heading"),
            }
            for chunk in chunks
        ]
        self.run(
            f"""
            MATCH (:IngestionJob {{id:$job_id, lease_token:$lease_token}})
                -[:FOR_DOCUMENT]->(d:Document {{id:$document_id}})
            UNWIND $chunks AS chunk
            MERGE (c:Chunk {{chunk_id:chunk.chunk_id}})
            ON CREATE SET c.document_id=$document_id,
                c.chunk_index=chunk.chunk_index,
                c.text=chunk.text,
                c.location_type=chunk.location_type,
                c.location_label=chunk.location_label,
                c.page_number=chunk.page_number,
                c.section_heading=chunk.section_heading,
                c.status='pending'
            ON MATCH SET c.location_type=chunk.location_type,
                c.location_label=chunk.location_label,
                c.page_number=chunk.page_number,
                c.section_heading=chunk.section_heading
            WITH d, c, chunk,
                c.text=chunk.text
                AND c.embedding_model=$model
                AND c.embedding_dimension=$dimension AS embedding_matches
            SET c.{self.embedding_property}=
                    CASE WHEN embedding_matches THEN c.{self.embedding_property} ELSE null END,
                c.status=CASE WHEN embedding_matches THEN 'processed' ELSE 'pending' END,
                c.text=chunk.text
            MERGE (d)-[:HAS_CHUNK]->(c)
            WITH DISTINCT d, size($chunks) AS expected_chunk_count
            SET d.expected_chunk_count=expected_chunk_count
            """,
            {
                "document_id": document_id,
                "chunks": records,
                "model": self.embedding_model,
                "dimension": self.embedding_dimensions,
                "job_id": job_id,
                "lease_token": lease_token,
            },
        )

    def update_document_metadata(
        self,
        document_id: int,
        file_type: str,
        num_pages: int,
        ocr_status: Optional[str],
        job_id: str,
        lease_token: str,
    ) -> None:
        self.run(
            """
            MATCH (:IngestionJob {id:$job_id, lease_token:$lease_token})
                -[:FOR_DOCUMENT]->(d:Document {id:$document_id})
            SET d.file_type=$file_type, d.num_pages=$num_pages,
                d.ocr_status=$ocr_status, d.updated_at=datetime()
            """,
            {
                "document_id": document_id,
                "file_type": file_type,
                "num_pages": num_pages,
                "ocr_status": ocr_status,
                "job_id": job_id,
                "lease_token": lease_token,
            },
        )

    def get_chunks_missing_embeddings(self, document_id: int) -> list[dict[str, Any]]:
        rows = self.run(
            f"""
            MATCH (d:Document {{id:$document_id}})-[:HAS_CHUNK]->(c:Chunk)
            WHERE c.chunk_id IS NOT NULL
                AND c.status <> 'legacy'
                AND c.chunk_index < d.expected_chunk_count
                AND c.{self.embedding_property} IS NULL
            RETURN c.chunk_index AS chunk_index, c.text AS text,
                c.page_number AS page_number, c.location_type AS location_type,
                c.location_label AS location_label,
                c.section_heading AS section_heading
            ORDER BY c.chunk_index
            """,
            {"document_id": document_id},
        )
        return [dict(row) for row in rows]

    def store_chunk_embeddings(
        self,
        document_id: int,
        records: list[dict[str, Any]],
        token_count: int,
        job_id: str,
        lease_token: str,
    ) -> None:
        if not records:
            return
        batch_id = str(uuid.uuid4())
        rows = self.run(
            f"""
            MATCH (:IngestionJob {{id:$job_id, lease_token:$lease_token}})
                -[:FOR_DOCUMENT]->(d:Document {{id:$document_id}})
            UNWIND $records AS record
            MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
            WHERE c.chunk_id=toString($document_id)+':'+toString(record.chunk_index)
            SET c.{self.embedding_property}=record.embedding,
                c.embedding_model=$model,
                c.embedding_dimension=$dimension,
                c.status='processed'
            WITH d, collect(c.chunk_index) AS chunk_indices
            CREATE (b:EmbeddingBatch {{
                id:$batch_id,
                document_id:$document_id,
                chunk_indices:chunk_indices,
                token_count:$token_count,
                status:'completed',
                created_at:datetime()
            }})
            RETURN size(chunk_indices) AS stored_count
            """,
            {
                "document_id": document_id,
                "records": records,
                "model": self.embedding_model,
                "dimension": self.embedding_dimensions,
                "token_count": token_count,
                "batch_id": batch_id,
                "job_id": job_id,
                "lease_token": lease_token,
            },
        )
        if not rows or int(rows[0]["stored_count"]) != len(records):
            raise RuntimeError("Neo4j did not persist every embedding in the batch")

    def record_failed_embedding_batch(
        self,
        document_id: int,
        chunk_indices: list[int],
        token_count: int,
        error_category: str,
        job_id: str,
        lease_token: str,
    ) -> None:
        self.run(
            """
            MATCH (:IngestionJob {id:$job_id, lease_token:$lease_token})
            CREATE (b:EmbeddingBatch {
                id:$batch_id,
                document_id:$document_id,
                chunk_indices:$chunk_indices,
                token_count:$token_count,
                status:'failed',
                error_category:$error_category,
                created_at:datetime()
            })
            """,
            {
                "batch_id": str(uuid.uuid4()),
                "document_id": document_id,
                "chunk_indices": chunk_indices,
                "token_count": token_count,
                "error_category": error_category,
                "job_id": job_id,
                "lease_token": lease_token,
            },
        )

    def mark_document_processed(
        self, document_id: int, job_id: str, lease_token: str
    ) -> None:
        self.run(
            f"""
            MATCH (j:IngestionJob {{id:$job_id, lease_token:$lease_token}})
                -[:FOR_DOCUMENT]->(d:Document {{id:$document_id}})
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(old:Chunk)
            WHERE old.chunk_id IS NULL OR old.chunk_index >= d.expected_chunk_count
            FOREACH (staleChunk IN CASE WHEN old IS NULL THEN [] ELSE [old] END |
                SET staleChunk.status='legacy',
                    staleChunk.{self.embedding_property}=null
            )
            WITH d, j
            SET d.status='processed', d.processing_stage='completed',
                d.error_message=null, d.updated_at=datetime()
            SET j.status='completed', j.stage='completed', j.progress=100,
                j.error_message=null, j.lease_token=null,
                j.lease_until=null, j.updated_at=datetime()
            """,
            {
                "document_id": document_id,
                "job_id": job_id,
                "lease_token": lease_token,
            },
        )

    def assert_embedding_backfill_complete(self) -> None:
        rows = self.run(
            f"""
            MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)
            WHERE c.status='processed'
                AND (
                    c.embedding_model IS NULL
                    OR c.embedding_model <> $model
                    OR c.embedding_dimension IS NULL
                    OR c.embedding_dimension <> $dimension
                    OR c.{self.embedding_property} IS NULL
                )
            RETURN d.id AS document_id
            ORDER BY d.id
            LIMIT 1
            """,
            {
                "model": self.embedding_model,
                "dimension": self.embedding_dimensions,
            },
        )
        if rows:
            raise RuntimeError(
                "Jina embedding backfill is incomplete for document "
                f"{rows[0]['document_id']}; reindex it or resume its ingestion "
                "job before querying"
            )

    def mark_document_paused(
        self,
        document_id: int,
        job_id: str,
        stage: str,
        error_message: str,
        lease_token: str,
    ) -> None:
        self.run(
            """
            MATCH (j:IngestionJob {id:$job_id, lease_token:$lease_token})
                -[:FOR_DOCUMENT]->(d:Document {id:$document_id})
            SET d.status='paused', d.processing_stage=$stage,
                d.error_message=$error_message, d.updated_at=datetime(),
                j.status='paused', j.stage=$stage, j.progress=null,
                j.error_message=$error_message, j.lease_token=null,
                j.lease_until=null, j.updated_at=datetime()
            """,
            {
                "document_id": document_id,
                "job_id": job_id,
                "stage": stage,
                "error_message": error_message,
                "lease_token": lease_token,
            },
        )

    def mark_document_failed(
        self,
        document_id: int,
        job_id: str,
        lease_token: str,
        error_message: str = "Processing failed; the original file was retained.",
    ) -> None:
        self.run(
            """
            MATCH (j:IngestionJob {id:$job_id, lease_token:$lease_token})
                -[:FOR_DOCUMENT]->(d:Document {id:$document_id})
            SET d.status='failed',
                d.processing_stage='failed',
                d.error_message=$error_message,
                d.updated_at=datetime()
            SET j.status='failed', j.stage='failed', j.progress=null,
                j.error_message=$error_message, j.lease_token=null,
                j.lease_until=null, j.updated_at=datetime()
            """,
            {
                "document_id": document_id,
                "job_id": job_id,
                "lease_token": lease_token,
                "error_message": error_message,
            },
        )

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.run(
            """
            MATCH (d:Document)
            OPTIONAL MATCH (j:IngestionJob)-[:FOR_DOCUMENT]->(d)
            WITH d, j ORDER BY j.created_at DESC
            WITH d, collect(j)[0] AS latest_job
            RETURN d, latest_job.id AS job_id
            ORDER BY d.created_at DESC
            """
        )
        return [
            self._document_dict(row["d"], row["job_id"]) for row in rows
        ]

    def get_document(self, document_id: int) -> Optional[dict[str, Any]]:
        rows = self.run(
            """
            MATCH (d:Document {id:$document_id})
            OPTIONAL MATCH (j:IngestionJob)-[:FOR_DOCUMENT]->(d)
            WITH d, j ORDER BY j.created_at DESC
            WITH d, collect(j)[0] AS latest_job
            RETURN d, latest_job.id AS job_id
            """,
            {"document_id": document_id},
        )
        return self._document_dict(rows[0]["d"], rows[0]["job_id"]) if rows else None

    def delete_document(self, document_id: int) -> Optional[dict[str, Any]]:
        document = self.get_document(document_id)
        if document is None:
            return None
        self.run(
            """
            MATCH (d:Document {id:$document_id})
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
            OPTIONAL MATCH (j:IngestionJob)-[:FOR_DOCUMENT]->(d)
            DETACH DELETE c, j, d
            """,
            {"document_id": document_id},
        )
        return document

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        rows = self.run(
            """
            MATCH (j:IngestionJob {id:$job_id})
            OPTIONAL MATCH (j)-[:FOR_DOCUMENT]->(d:Document)
            RETURN j, d.id AS document_id
            """,
            {"job_id": job_id},
        )
        if not rows:
            return None
        job = rows[0]["j"]
        return {
            "job_id": str(job["id"]),
            "status": job["status"],
            "progress": int(job["progress"]) if job.get("progress") is not None else None,
            "stage": job.get("stage"),
            "error_message": job.get("error_message"),
            "document_id": rows[0]["document_id"],
        }

    def reserve_embedding_request(self, token_count: int) -> str:
        from core.config import get_settings

        config = get_settings()
        if config.embedding_max_rpm is None or config.embedding_max_tpm is None:
            raise RuntimeError(
                "Set JINA_EMBEDDING_MAX_RPM and JINA_EMBEDDING_MAX_TPM "
                "from the Jina account dashboard"
            )
        token_budget = (
            config.embedding_token_budget_per_minute
            or config.embedding_max_tpm
        )
        if token_count <= 0 or token_count > token_budget:
            raise ValueError("Embedding request exceeds the configured token budget")

        while True:
            now_ms = int(time.time() * 1000)
            wait_ms = 0
            reservation_id = str(uuid.uuid4())
            with self.driver.session(database=self.database) as session:
                transaction = session.begin_transaction()
                try:
                    transaction.run(
                        """
                        MERGE (l:EmbeddingRateLimiter {name:$limiter_name})
                        ON CREATE SET l.lock_sequence=0
                        SET l.lock_sequence=l.lock_sequence+1
                        RETURN l.lock_sequence AS lock_sequence
                        """,
                        {"limiter_name": EMBEDDING_RATE_LIMITER_NAME},
                    ).single()
                    reservations = list(
                        transaction.run(
                            """
                            MATCH (r:EmbeddingRequestReservation {name:$limiter_name})
                            WHERE r.timestamp_ms > $cutoff
                            RETURN r.timestamp_ms AS timestamp_ms, r.tokens AS tokens
                            ORDER BY r.timestamp_ms
                            """,
                            {
                                "limiter_name": EMBEDDING_RATE_LIMITER_NAME,
                                "cutoff": now_ms - 60_000,
                            },
                        )
                    )
                    used_tokens = sum(int(row["tokens"]) for row in reservations)
                    if len(reservations) >= config.embedding_max_rpm:
                        wait_ms = max(
                            wait_ms,
                            int(reservations[0]["timestamp_ms"]) + 60_000 - now_ms,
                        )
                    if used_tokens + token_count > token_budget:
                        remaining = used_tokens + token_count - token_budget
                        for row in reservations:
                            remaining -= int(row["tokens"])
                            if remaining <= 0:
                                wait_ms = max(
                                    wait_ms,
                                    int(row["timestamp_ms"]) + 60_000 - now_ms,
                                )
                                break

                    if wait_ms <= 0:
                        transaction.run(
                            """
                            CREATE (:EmbeddingRequestReservation {
                                name:$limiter_name,
                                id:$reservation_id,
                                timestamp_ms:$timestamp_ms,
                                tokens:$tokens
                            })
                            """,
                            {
                                "reservation_id": reservation_id,
                                "timestamp_ms": now_ms,
                                "tokens": token_count,
                                "limiter_name": EMBEDDING_RATE_LIMITER_NAME,
                            },
                        )
                        transaction.run(
                            """
                            MATCH (l:EmbeddingRateLimiter {name:$limiter_name})
                            SET l.last_reservation_ms=$timestamp_ms
                            """,
                            {
                                "timestamp_ms": now_ms,
                                "limiter_name": EMBEDDING_RATE_LIMITER_NAME,
                            },
                        )
                        transaction.run(
                            """
                            MATCH (r:EmbeddingRequestReservation {name:$limiter_name})
                            WHERE r.timestamp_ms <= $cutoff
                            DETACH DELETE r
                            """,
                            {
                                "cutoff": now_ms - 60_000,
                                "limiter_name": EMBEDDING_RATE_LIMITER_NAME,
                            },
                        )
                        transaction.commit()
                        return reservation_id
                    transaction.rollback()
                except Exception:
                    transaction.rollback()
                    raise
                finally:
                    transaction.close()
            time.sleep(max(wait_ms / 1000, 0.01))

    def update_embedding_reservation(
        self, reservation_id: str, actual_tokens: int
    ) -> None:
        self.run(
            """
            MATCH (r:EmbeddingRequestReservation {id:$reservation_id})
            SET r.tokens=$tokens
            """,
            {"reservation_id": reservation_id, "tokens": actual_tokens},
        )

    def reserve_groq_request(
        self,
        token_count: int,
        cancellation_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from core.config import get_settings
        from services.groq_rate_limiter import (
            GroqAdmissionError,
            GroqLimiterUnavailableError,
        )

        config = get_settings()
        if token_count <= 0 or token_count > config.groq_internal_tpm:
            logger.warning(
                "Groq request rejected",
                extra={
                    "provider": "groq",
                    "event": "rejected",
                    "estimated_tokens": token_count,
                    "remaining_internal_tpm": config.groq_internal_tpm,
                    "error_category": "token_budget",
                },
            )
            raise GroqAdmissionError("token_budget", 60)
        if cancellation_event is not None and cancellation_event.is_set():
            raise GroqAdmissionError("cancelled", 1)

        now_ms = int(time.time() * 1000)
        queue_deadline_ms = (
            now_ms + config.groq_queue_wait_timeout_seconds * 1000
        )
        reservation_id = str(uuid.uuid4())
        queue_count = 0
        with self.driver.session(database=self.database) as session:
            transaction = session.begin_transaction()
            try:
                self._lock_groq_limiter(transaction)
                self._cleanup_groq_reservations(transaction, now_ms)
                queue_row = transaction.run(
                    """
                    MATCH (r:GroqRequestReservation {name:$name, state:'queued'})
                    RETURN count(r) AS queued
                    """,
                    {"name": GROQ_RATE_LIMITER_NAME},
                ).single()
                queue_count = int(queue_row["queued"])
                if queue_count >= config.groq_max_queued_requests:
                    transaction.commit()
                    logger.warning(
                        "Groq request rejected",
                        extra={
                            "provider": "groq",
                            "event": "rejected",
                            "queue_size": queue_count,
                            "error_category": "queue_full",
                        },
                    )
                    raise GroqAdmissionError(
                        "queue_full", config.groq_queue_wait_timeout_seconds
                    )

                ticket_row = transaction.run(
                    """
                    MATCH (l:GroqRateLimiter {name:$name})
                    SET l.next_ticket=coalesce(l.next_ticket, 0)+1
                    RETURN l.next_ticket AS ticket
                    """,
                    {"name": GROQ_RATE_LIMITER_NAME},
                ).single()
                ticket = int(ticket_row["ticket"])
                transaction.run(
                    """
                    CREATE (:GroqRequestReservation {
                        name:$name, id:$id, state:'queued', ticket:$ticket,
                        tokens:$tokens, created_ms:$now, queue_deadline_ms:$deadline
                    })
                    """,
                    {
                        "name": GROQ_RATE_LIMITER_NAME,
                        "id": reservation_id,
                        "ticket": ticket,
                        "tokens": token_count,
                        "now": now_ms,
                        "deadline": queue_deadline_ms,
                    },
                )
                transaction.commit()
            except GroqAdmissionError:
                raise
            except Exception as exc:
                transaction.rollback()
                logger.error(
                    "Groq limiter unavailable (%s)", type(exc).__name__
                )
                raise GroqLimiterUnavailableError from exc
            finally:
                transaction.close()

        queue_logged = False
        admission_retry_after = config.groq_queue_wait_timeout_seconds
        while True:
            if cancellation_event is not None and cancellation_event.is_set():
                with self.driver.session(database=self.database) as session:
                    transaction = session.begin_transaction()
                    try:
                        self._lock_groq_limiter(transaction)
                        transaction.run(
                            "MATCH (r:GroqRequestReservation {id:$id}) DETACH DELETE r",
                            {"id": reservation_id},
                        )
                        transaction.commit()
                    except Exception as exc:
                        transaction.rollback()
                        logger.error(
                            "Groq limiter cancellation cleanup failed (%s)",
                            type(exc).__name__,
                        )
                        raise GroqLimiterUnavailableError from exc
                    finally:
                        transaction.close()
                logger.info(
                    "Groq request cancelled",
                    extra={
                        "provider": "groq",
                        "event": "cancelled",
                    },
                )
                raise GroqAdmissionError("cancelled", 1)
            now_ms = int(time.time() * 1000)
            wait_ms = 100
            admitted: dict[str, Any] | None = None
            timed_out = False
            with self.driver.session(database=self.database) as session:
                transaction = session.begin_transaction()
                try:
                    self._lock_groq_limiter(transaction)
                    self._cleanup_groq_reservations(transaction, now_ms)
                    current = transaction.run(
                        """
                        MATCH (r:GroqRequestReservation {id:$id})
                        RETURN r.state AS state, r.ticket AS ticket,
                               r.queue_deadline_ms AS deadline,
                               r.created_ms AS created_ms
                        """,
                        {"id": reservation_id},
                    ).single()
                    if current is None or now_ms >= int(current["deadline"]):
                        transaction.run(
                            "MATCH (r:GroqRequestReservation {id:$id}) DETACH DELETE r",
                            {"id": reservation_id},
                        )
                        transaction.commit()
                        timed_out = True
                    else:
                        head = transaction.run(
                            """
                            MATCH (r:GroqRequestReservation {name:$name, state:'queued'})
                            RETURN r.id AS id ORDER BY r.ticket LIMIT 1
                            """,
                            {"name": GROQ_RATE_LIMITER_NAME},
                        ).single()
                        active = transaction.run(
                            """
                            MATCH (r:GroqRequestReservation {
                                name:$name, state:'in_flight'
                            })
                            WHERE r.lease_expires_ms > $now
                            RETURN count(r) AS active,
                                   min(r.lease_expires_ms) AS next_lease
                            """,
                            {"name": GROQ_RATE_LIMITER_NAME, "now": now_ms},
                        ).single()
                        window_rows = list(
                            transaction.run(
                                """
                                MATCH (r:GroqRequestReservation {name:$name})
                                WHERE r.state='in_flight'
                                   OR (r.state='completed'
                                       AND (r.admitted_ms > $cutoff
                                            OR r.token_accounted_ms > $cutoff))
                                RETURN r.admitted_ms AS admitted_ms,
                                       r.token_accounted_ms AS token_accounted_ms,
                                       r.state AS state,
                                       r.accounted_tokens AS tokens
                                """,
                                {
                                    "name": GROQ_RATE_LIMITER_NAME,
                                    "cutoff": now_ms
                                    - config.groq_rate_window_seconds * 1000,
                                },
                            )
                        )
                        active_count = int(active["active"])
                        request_rows = [
                            row
                            for row in window_rows
                            if int(row["admitted_ms"])
                            > now_ms - config.groq_rate_window_seconds * 1000
                        ]
                        token_rows = [
                            row
                            for row in window_rows
                            if row["state"] == "in_flight"
                            or int(row["token_accounted_ms"])
                            > now_ms - config.groq_rate_window_seconds * 1000
                        ]
                        rpm_available = len(request_rows) < config.groq_internal_rpm
                        used_tokens = sum(int(row["tokens"]) for row in token_rows)
                        tpm_available = (
                            used_tokens + token_count <= config.groq_internal_tpm
                        )
                        is_head = head is not None and head["id"] == reservation_id
                        if (
                            is_head
                            and active_count < config.groq_max_concurrent_requests
                            and rpm_available
                            and tpm_available
                            and not (
                                cancellation_event is not None
                                and cancellation_event.is_set()
                            )
                        ):
                            transaction.run(
                                """
                                MATCH (r:GroqRequestReservation {id:$id})
                                SET r.state='in_flight',
                                    r.admitted_ms=$now,
                                    r.token_accounted_ms=$now,
                                    r.reserved_tokens=$tokens,
                                    r.accounted_tokens=$tokens,
                                    r.lease_expires_ms=$lease,
                                    r.window_expires_ms=$window
                                """,
                                {
                                    "id": reservation_id,
                                    "now": now_ms,
                                    "tokens": token_count,
                                    "lease": now_ms
                                    + config.groq_reservation_lease_seconds * 1000,
                                    "window": now_ms
                                    + config.groq_rate_window_seconds * 1000,
                                },
                            )
                            transaction.commit()
                            admitted = {
                                "reservation_id": reservation_id,
                                "queue_wait_seconds": max(
                                    0, (now_ms - int(current["created_ms"])) / 1000
                                ),
                                "remaining_rpm": max(
                                    0,
                                    config.groq_internal_rpm
                                    - len(request_rows)
                                    - 1,
                                ),
                                "remaining_tpm": max(
                                    0,
                                    config.groq_internal_tpm
                                    - used_tokens
                                    - token_count,
                                ),
                            }
                        else:
                            if not queue_logged:
                                logger.info(
                                    "Groq request queued",
                                    extra={
                                        "provider": "groq",
                                        "event": "queued",
                                        "queue_size": queue_count + 1,
                                        "estimated_tokens": token_count,
                                    },
                                )
                                queue_logged = True
                            if now_ms >= queue_deadline_ms:
                                transaction.run(
                                    "MATCH (r:GroqRequestReservation {id:$id}) DETACH DELETE r",
                                    {"id": reservation_id},
                                )
                                transaction.commit()
                                timed_out = True
                            else:
                                if is_head and (
                                    not rpm_available or not tpm_available
                                ):
                                    wait_ms = self._groq_quota_wait_ms(
                                        request_rows,
                                        token_rows,
                                        token_count,
                                        config.groq_internal_rpm,
                                        config.groq_internal_tpm,
                                        now_ms,
                                        config.groq_rate_window_seconds * 1000,
                                    )
                                    admission_retry_after = max(
                                        admission_retry_after,
                                        int((wait_ms + 999) / 1000),
                                    )
                                if (
                                    not is_head
                                    or active_count
                                    >= config.groq_max_concurrent_requests
                                ):
                                    next_lease = active.get("next_lease")
                                    lease_wait = (
                                        max(10, int(next_lease) - now_ms)
                                        if next_lease is not None
                                        else 100
                                    )
                                    wait_ms = min(wait_ms, lease_wait, 250)
                                wait_ms = min(
                                    max(wait_ms, 10),
                                    max(10, queue_deadline_ms - now_ms),
                                )
                                transaction.commit()
                except Exception as exc:
                    transaction.rollback()
                    logger.error(
                        "Groq limiter unavailable (%s)", type(exc).__name__
                    )
                    raise GroqLimiterUnavailableError from exc
                finally:
                    transaction.close()

            if timed_out:
                logger.warning(
                    "Groq request rejected",
                    extra={
                        "provider": "groq",
                        "event": "rejected",
                        "queue_wait_ms": max(
                            0, int(config.groq_queue_wait_timeout_seconds * 1000)
                        ),
                        "error_category": "queue_timeout",
                    },
                )
                raise GroqAdmissionError(
                    "queue_timeout", max(
                        config.groq_queue_wait_timeout_seconds,
                        admission_retry_after,
                    )
                )
            if admitted is not None:
                logger.info(
                    "Groq request admitted",
                    extra={
                        "provider": "groq",
                        "event": "admitted",
                        "estimated_tokens": token_count,
                        "remaining_internal_rpm": admitted["remaining_rpm"],
                        "remaining_internal_tpm": admitted["remaining_tpm"],
                        "queue_wait_ms": round(
                            admitted["queue_wait_seconds"] * 1000, 2
                        ),
                    },
                )
                return admitted
            if cancellation_event is not None:
                cancellation_event.wait(wait_ms / 1000)
            else:
                time.sleep(wait_ms / 1000)

    @staticmethod
    def _lock_groq_limiter(transaction: Any) -> None:
        transaction.run(
            """
            MERGE (l:GroqRateLimiter {name:$name})
            ON CREATE SET l.lock_sequence=0, l.next_ticket=0
            SET l.lock_sequence=l.lock_sequence+1
            RETURN l.lock_sequence AS lock_sequence
            """,
            {"name": GROQ_RATE_LIMITER_NAME},
        ).single()

    @staticmethod
    def _cleanup_groq_reservations(transaction: Any, now_ms: int) -> None:
        transaction.run(
            """
            MATCH (r:GroqRequestReservation {name:$name})
            WHERE (r.state='queued' AND r.queue_deadline_ms <= $now)
               OR (r.state='in_flight' AND r.lease_expires_ms <= $now)
               OR (r.state='completed' AND r.window_expires_ms <= $now)
            DETACH DELETE r
            """,
            {"name": GROQ_RATE_LIMITER_NAME, "now": now_ms},
        )

    @staticmethod
    def _groq_quota_wait_ms(
        request_rows: list[Any],
        token_rows: list[Any],
        token_count: int,
        rpm_budget: int,
        tpm_budget: int,
        now_ms: int,
        window_ms: int,
    ) -> int:
        wait_ms = 100
        if len(request_rows) >= rpm_budget:
            wait_ms = max(
                wait_ms,
                min(int(row["admitted_ms"]) for row in request_rows)
                + window_ms
                - now_ms,
            )
        used_tokens = sum(int(row["tokens"]) for row in token_rows)
        if used_tokens + token_count > tpm_budget:
            remaining = used_tokens + token_count - tpm_budget
            for row in sorted(
                token_rows, key=lambda item: int(item["token_accounted_ms"])
            ):
                remaining -= int(row["tokens"])
                if remaining <= 0:
                    wait_ms = max(
                        wait_ms,
                        int(row["token_accounted_ms"]) + window_ms - now_ms,
                    )
                    break
        return max(10, wait_ms)

    def finish_groq_request(
        self, reservation_id: str, actual_tokens: int | None = None
    ) -> None:
        if actual_tokens is not None and actual_tokens < 0:
            raise ValueError("actual_tokens cannot be negative")
        from core.config import get_settings

        config = get_settings()
        completed_ms = int(time.time() * 1000)
        try:
            with self.driver.session(database=self.database) as session:
                transaction = session.begin_transaction()
                try:
                    self._lock_groq_limiter(transaction)
                    result = transaction.run(
                        """
                        MATCH (r:GroqRequestReservation {
                            id:$id, state:'in_flight'
                        })
                        SET r.state='completed',
                            r.accounted_tokens=coalesce(
                                $actual_tokens, r.reserved_tokens
                            ),
                            r.completed_ms=$now,
                            r.token_accounted_ms=$now,
                            r.window_expires_ms=$window,
                            r.lease_expires_ms=$now
                        RETURN r.id AS id, r.accounted_tokens AS tokens
                        """,
                        {
                            "id": reservation_id,
                            "actual_tokens": actual_tokens,
                            "now": completed_ms,
                            "window": completed_ms
                            + config.groq_rate_window_seconds * 1000,
                        },
                    ).single()
                    transaction.commit()
                except Exception:
                    transaction.rollback()
                    raise
                finally:
                    transaction.close()
        except Exception as exc:
            logger.error("Groq limiter reconciliation failed (%s)", type(exc).__name__)
            raise GroqLimiterUnavailableError from exc
        if not result:
            logger.warning(
                "Groq reservation reconciliation missed",
                extra={
                    "provider": "groq",
                    "event": "reconciliation_missed",
                },
            )
            return
        logger.info(
            "Groq reservation reconciled",
            extra={
                "provider": "groq",
                "event": "completed",
                "actual_tokens": actual_tokens,
                "accounted_tokens": int(result["tokens"]),
            },
        )

    def vector_search(
        self,
        query_vector: list[float],
        limit: int,
        document_id: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if len(query_vector) != self.embedding_dimensions:
            raise ValueError(
                f"Jina query embedding must have {self.embedding_dimensions} dimensions"
            )
        self.assert_embedding_backfill_complete()
        index_rows = self.run(
            """
            SHOW INDEXES YIELD name, type, state, options, properties
            RETURN name, type, state, options, properties
            """
        )
        active_index = self._validate_embedding_index(index_rows)
        candidates: dict[tuple[int, int], dict[str, Any]] = {}
        for index in index_rows:
            index_name = str(index["name"])
            if index_name != active_index["name"]:
                continue
            query = """
                CALL db.index.vector.queryNodes($index_name, $limit, $query_vector)
                YIELD node AS c, score
                WHERE c.status='processed'
            """
            parameters: dict[str, Any] = {
                "index_name": index_name,
                "limit": limit,
                "query_vector": query_vector,
            }
            if document_id is not None:
                query += " AND c.document_id=$document_id"
                parameters["document_id"] = document_id
            query += """
                MATCH (d:Document)-[:HAS_CHUNK]->(c)
                WHERE d.status='processed'
                RETURN c, d, score
            """
            for row in self.run(query, parameters):
                key = (int(row["d"]["id"]), int(row["c"]["chunk_index"]))
                if key not in candidates or float(row["score"]) > candidates[key]["score"]:
                    candidates[key] = {
                        "chunk": row["c"],
                        "document": row["d"],
                        "score": float(row["score"]),
                    }
        return sorted(
            candidates.values(), key=lambda result: result["score"], reverse=True
        )[:limit]

    @staticmethod
    def _document_dict(document: Any, job_id: Optional[str] = None) -> dict[str, Any]:
        created_at = document.get("created_at")
        if hasattr(created_at, "iso_format"):
            created_at = created_at.iso_format()
        elif isinstance(created_at, datetime):
            created_at = created_at.isoformat()
        else:
            created_at = str(created_at) if created_at is not None else datetime.now(timezone.utc).isoformat()
        return {
            "id": int(document["id"]),
            "original_filename": document["original_filename"],
            "storage_key": document["storage_key"],
            "file_type": document.get("file_type", "unknown"),
            "num_pages": int(document.get("num_pages", 0)),
            "status": document["status"],
            "ocr_status": document.get("ocr_status"),
            "error_message": document.get("error_message"),
            "processing_stage": document.get("processing_stage"),
            "job_id": str(job_id) if job_id is not None else None,
            "created_at": created_at,
        }
