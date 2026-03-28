import logging
import threading
from pathlib import Path
from typing import Any, List

from llama_index.core.data_structs import IndexDict
from llama_index.core.embeddings.utils import EmbedType
from llama_index.core.indices import VectorStoreIndex, load_index_from_storage
from llama_index.core.indices.base import BaseIndex
from llama_index.core.ingestion import run_transformations
from llama_index.core.schema import BaseNode, Document, TransformComponent
from llama_index.core.storage import StorageContext
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

from app.components.ingest.ingest_helper import IngestionHelper
from app.components.ingest.doc_id_utils import ensure_doc_id
from app.paths import local_data_path

logger = logging.getLogger(__name__)

class IngestComponent:
    def __init__(
        self,
        storage_context: StorageContext,
        embed_model: EmbedType,
        transformations: list[TransformComponent],
    ) -> None:
        self.storage_context = storage_context
        self.embed_model = embed_model
        self.transformations = transformations
        self.show_progress = True
        self._index_thread_lock = threading.Lock()
        self._index = self._initialize_index()

    def _initialize_index(self) -> BaseIndex[IndexDict]:
        """Initialize the index from the storage context."""
        try:
            index = load_index_from_storage(
                storage_context=self.storage_context,
                store_nodes_override=True,
                show_progress=self.show_progress,
                embed_model=self.embed_model,
                transformations=self.transformations,
            )
            logger.debug("Successfully loaded existing index")
        except ValueError:
            logger.info("Creating a new vector store index")
            index = VectorStoreIndex.from_documents(
                [],
                storage_context=self.storage_context,
                store_nodes_override=True,
                show_progress=self.show_progress,
                embed_model=self.embed_model,
                transformations=self.transformations,
            )
            index.storage_context.persist(persist_dir=local_data_path)
        return index

    def _save_index(self) -> None:
        self._index.storage_context.persist(persist_dir=local_data_path)

    async def ingest_text(
        self,
        conversation_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        logger.info("Ingesting text for conversation_id=%s", conversation_id)
        # Create a document from text
        document = Document(text=text, metadata=metadata or {})
        ensure_doc_id(document)
        document.metadata["conversation_id"] = conversation_id
        
        return await self._save_docs([document])


    async def delete(self, doc_id: str) -> None:
        with self._index_thread_lock:
            try:
                self._index.delete_ref_doc(doc_id, delete_from_docstore=True)
                self._save_index()
            except Exception as e:
                logger.error(f"Failed to delete document {doc_id}: {str(e)}")

    async def delete_by_metadata(self, key: str, value: Any) -> None:
        try:
            filters = MetadataFilters(filters=[MetadataFilter(key=key, value=value)])
            self._index.vector_store.delete_nodes(filters=filters)
            self._save_index()
        except Exception as e:
            logger.error(f"Failed to delete by metadata {key}={value}: {str(e)}")

    async def _save_docs(self, documents: list[Document]) -> list[Document]:
        nodes = run_transformations(
            documents,
            self.transformations,
            show_progress=self.show_progress,
        )
        
        with self._index_thread_lock:
            try:
                self._index.insert_nodes(nodes)
                for document in documents:
                    self._index.docstore.set_document_hash(
                        document.get_doc_id(), document.hash
                    )
                self._save_index()
            except Exception as e:
                logger.error(f"Failed to save documents: {str(e)}")
                raise
        return documents

def get_ingestion_component(
    storage_context: StorageContext,
    embed_model: EmbedType,
    transformations: list[TransformComponent],
    **kwargs: Any,
) -> IngestComponent:
    """Compatibility wrapper for getting the ingestion component."""
    return IngestComponent(
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=transformations,
    )