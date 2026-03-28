import logging
import os
import shutil
import time
from typing import Optional
from injector import inject, singleton
from llama_index.core.vector_stores.types import VectorStore
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.indices.base import BaseIndex
from pydantic import ValidationError

from app.settings.settings import Settings
from app.server.chat.model import ContextFilter

logger = logging.getLogger(__name__)

@singleton
class VectorStoreComponent:
    vector_store: VectorStore

    @inject
    def __init__(self, settings: Settings) -> None:
        if settings.vectorstore and settings.vectorstore.database == "qdrant":
            try:
                from llama_index.vector_stores.qdrant import QdrantVectorStore
                import qdrant_client
            except ImportError:
                raise ImportError("Qdrant dependencies not found, install with `pip install qdrant_client llama-index-vector-stores-qdrant`")
            
            # Use Local Qdrant by default unless URL is provided
            if settings.qdrant and settings.qdrant.url:
                client = qdrant_client.QdrantClient(url=settings.qdrant.url, api_key=settings.qdrant.api_key)
                aclient = qdrant_client.AsyncQdrantClient(url=settings.qdrant.url, api_key=settings.qdrant.api_key)
            else:
                from app.paths import local_data_path
                qdrant_path = str(local_data_path / "qdrant")
                
                # --- AUTO-RESET ARMOR: Handle Corrupted Local Data ---
                try:
                    logger.info(f"Connecting to Qdrant at {qdrant_path}")
                    client = qdrant_client.QdrantClient(path=qdrant_path)
                except Exception as e:
                    # Catch Pydantic/Version conflict errors
                    if "ValidationError" in str(type(e)) or "Extra inputs" in str(e):
                        logger.warning(f"Corrupted Qdrant metadata detected at {qdrant_path}. Attempting AUTO-RESET.")
                        corrupted_path = f"{qdrant_path}_corrupted_{int(time.time())}"
                        try:
                            if os.path.exists(qdrant_path):
                                os.rename(qdrant_path, corrupted_path)
                            client = qdrant_client.QdrantClient(path=qdrant_path)
                            logger.info("Successfully reset Qdrant and started fresh database.")
                        except Exception as reset_err:
                            logger.error(f"AUTO-RESET Failed: {reset_err}. Please manually delete {qdrant_path}")
                            raise e
                    else:
                        raise e
                
                collection_name = "conversation_summaries_store"
                # Check if collection exists, if not create it
                collections = client.get_collections().collections
                exists = any(c.name == collection_name for c in collections)
                if not exists:
                    from qdrant_client.http import models as rest_models
                    client.create_collection(
                        collection_name=collection_name,
                        vectors_config=rest_models.VectorParams(
                            size=settings.embedding.embed_dim, # Automatically uses dimensions mapped from configuration
                            distance=rest_models.Distance.COSINE,
                        ),
                    )
                
                aclient = None # Local mode doesn't support async client easily
            
            self.vector_store = QdrantVectorStore(
                client=client, 
                collection_name="conversation_summaries_store"
            )
            
            # Hotfix for Pydantic compatibility bug causing missing private attributes
            try:
                self.vector_store._client = client
                self.vector_store._aclient = aclient
                self.vector_store._collection_initialized = True
            except Exception:
                object.__setattr__(self.vector_store, '_client', client)
                object.__setattr__(self.vector_store, '_aclient', aclient)
                object.__setattr__(self.vector_store, '_collection_initialized', True)
                
        else:
            # Fallback to SimpleVectorStore
            from llama_index.core.vector_stores import SimpleVectorStore
            from app.paths import local_data_path
            
            try:
                self.vector_store = SimpleVectorStore.from_persist_dir(persist_dir=str(local_data_path))
            except FileNotFoundError:
                logger.debug("Local vector store not found, creating a new one")
                self.vector_store = SimpleVectorStore()

    def get_retriever(
        self,
        index: BaseIndex,
        context_filter: Optional[ContextFilter] = None,
        similarity_top_k: int = 2,
    ) -> VectorIndexRetriever:
        """Get a retriever for the given index."""
        return VectorIndexRetriever(
            index=index,
            similarity_top_k=similarity_top_k,
        )
