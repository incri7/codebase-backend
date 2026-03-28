import logging
import nest_asyncio
from injector import Injector
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from llama_index.core.callbacks import CallbackManager
from llama_index.core.callbacks.global_handlers import create_global_handler
from llama_index.core.settings import Settings as LlamaIndexSettings

from app.settings.settings import Settings
from app.server.chat.chat_router import chat_router
from app.server.health.health_router import health_router
from app.server.ingest.ingest_router import ingest_router
from app.server.embeddings.embeddings_router import embeddings_router
from app.server.cache.cache_router import router as cache_router
from app.server.agents.memory_worker import start_memory_worker
import asyncio

# Patch asyncio to allow nested event loops (required for LlamaIndex sync tools in async context)
nest_asyncio.apply()

logger = logging.getLogger(__name__)

def create_app(root_injector: Injector) -> FastAPI:
    """Create the FastAPI application with dependency injection."""
    
    app = FastAPI(
        title="AI Platform API",
        description="Streamlined Conversational AI Platform with RAG support",
        version="0.1.0"
    )
    
    # Use middleware for regular HTTP requests
    @app.middleware("http")
    async def injector_middleware(request: Request, call_next):
        request.state.injector = root_injector
        response = await call_next(request)
        return response
    
    # Include only essential routers
    app.include_router(chat_router)
    app.include_router(ingest_router)
    app.include_router(embeddings_router)
    app.include_router(cache_router)
    app.include_router(health_router)

    # Add LlamaIndex simple observability
    global_handler = create_global_handler("simple")
    LlamaIndexSettings.callback_manager = CallbackManager([global_handler])
    
    # Set up basic CORS
    settings = root_injector.get(Settings)
    if settings.server.cors.enabled:
        app.add_middleware(
            CORSMiddleware,
            allow_credentials=True,
            allow_origins=["*"], # Allow all for local testing
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    @app.on_event("startup")
    async def startup_event():
        logger.info("Starting background Memory Worker...")
        asyncio.create_task(start_memory_worker(root_injector))

    return app