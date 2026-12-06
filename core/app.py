"""FastAPI application factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import get_settings
from db.conversations import ConversationStore
from db.neo4j import Neo4jGraph

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        graph = Neo4jGraph(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password,
            database=settings.neo4j_database,
        )
        try:
            graph.connect()
            graph.initialize_schema(
                settings.embedding_dimensions, settings.jina_embedding_model
            )
            recovered_jobs = graph.recover_expired_ingestion_jobs()
            if recovered_jobs:
                logger.warning(
                    "Paused %d ingestion jobs with expired worker leases",
                    recovered_jobs,
                )
        except Exception as exc:
            logger.exception("Neo4j initialization failed")
            app.state.database_error = str(exc)
            graph = None
        else:
            app.state.database_error = None
        app.state.neo4j = graph

        conversation_store = None
        if settings.conversation_database_url:
            conversation_store = ConversationStore(
                settings.conversation_database_url
            )
            try:
                await conversation_store.open()
            except Exception as exc:
                logger.error(
                    "Conversation database initialization failed (%s)",
                    type(exc).__name__,
                )
                await conversation_store.close()
                conversation_store = None
                app.state.conversation_database_error = True
            else:
                app.state.conversation_database_error = False
        else:
            logger.error("Conversation database is not configured")
            app.state.conversation_database_error = True
        app.state.conversations = conversation_store

        yield

        if conversation_store:
            await conversation_store.close()
        if graph:
            graph.close()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    allowed_origins = {
        origin.strip()
        for origin in settings.cors_origins.split(",")
        if origin.strip()
    }
    allowed_origins.update({
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    })
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(allowed_origins),
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=[method.strip() for method in settings.cors_allow_methods.split(",")],
        allow_headers=[header.strip() for header in settings.cors_allow_headers.split(",")],
    )
    app.include_router(router)
    return app
