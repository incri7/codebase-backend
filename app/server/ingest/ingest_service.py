import logging
from typing import Any, List, Optional
from enum import Enum

from injector import inject, singleton
from llama_index.core.node_parser import (
    SentenceSplitter, 
    HierarchicalNodeParser,
)
from llama_index.core.storage import StorageContext
from llama_index.core.schema import BaseNode, Document, NodeWithScore

from app.components.embedding.embedding_component import EmbeddingComponent
from app.components.ingest.ingest_component import get_ingestion_component
from app.components.llm.llm_component import LLMComponent
from app.components.node_store.node_store_component import NodeStoreComponent
from app.components.vector_store.vector_store_component import VectorStoreComponent
from app.components.entity.entity_component import EntityComponent
from app.server.ingest.model import ConversationSummary
from app.settings.settings import Settings

logger = logging.getLogger(__name__)

class ChunkingStrategy(str, Enum):
    HIERARCHICAL = "hierarchical"
    RECURSIVE = "recursive"

@singleton
class IngestService:
    @inject
    def __init__(
        self,
        settings: Settings,
        llm_component: LLMComponent,
        vector_store_component: VectorStoreComponent,
        embedding_component: EmbeddingComponent,
        node_store_component: NodeStoreComponent,
        entity_component: EntityComponent,
    ) -> None:
        self.settings = settings
        self.embedding_model = embedding_component.embedding_model
        self.entity_component = entity_component
        self.storage_context = StorageContext.from_defaults(
            vector_store=vector_store_component.vector_store,
            docstore=node_store_component.doc_store,
            index_store=node_store_component.index_store,
        )
        
    def _get_node_parser(self, strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int):
        if strategy == ChunkingStrategy.HIERARCHICAL:
            return HierarchicalNodeParser.from_defaults(
                chunk_sizes=[chunk_size * 4, chunk_size * 2, chunk_size],
                chunk_overlap=chunk_overlap,
            )
        else:
            return SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

    async def ingest_text(
        self, 
        conversation_id: str, 
        text: str, 
        metadata: Optional[dict[str, Any]] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
    ) -> list[ConversationSummary]:
        logger.info("Ingesting conversation summary: %s", conversation_id)
        
        node_parser = self._get_node_parser(strategy, chunk_size, chunk_overlap)
        transformations = [node_parser]
        if self.entity_component.enabled:
            transformations.append(self.entity_component)
        transformations.append(self.embedding_model)

        ingest_component = get_ingestion_component(
            self.storage_context,
            embed_model=self.embedding_model,
            transformations=transformations,
        )
        
        # We pass conversation_id in place of file_name
        documents = await ingest_component.ingest_text(conversation_id, text, metadata)
        return [ConversationSummary.from_document(document) for document in documents]

    def list_ingested(self) -> list[ConversationSummary]:
        ingested_summaries: list[ConversationSummary] = []
        docstore = self.storage_context.docstore
        ref_docs = docstore.get_all_ref_doc_info()

        if not ref_docs:
            return ingested_summaries

        for doc_id, ref_doc_info in ref_docs.items():
            doc_metadata = None
            if ref_doc_info and ref_doc_info.metadata:
                doc_metadata = ConversationSummary.curate_metadata(ref_doc_info.metadata)
            ingested_summaries.append(
                ConversationSummary(
                    object="ingest.summary",
                    summary_id=doc_id,
                    doc_metadata=doc_metadata,
                )
            )
        return ingested_summaries

    async def delete(self, summary_id: str) -> None:
        ingest_component = get_ingestion_component(
            self.storage_context,
            embed_model=self.embedding_model,
            transformations=[],
        )
        await ingest_component.delete(summary_id)