from typing import Any, Literal, Optional, List
from llama_index.core.schema import Document, NodeWithScore, BaseNode
from pydantic import BaseModel, Field
import uuid

class ConversationSummary(BaseModel):
    object: Literal["ingest.summary"] = "ingest.summary"
    summary_id: str = Field(examples=["c202d5e6-7b69-4869-81cc-dd574ee8ee11"])
    doc_metadata: dict[str, Any] | None = Field(
        default=None,
        examples=[
            {
                "conversation_title": "Meeting with Client X",
                "date": "2024-03-28",
            }
        ]
    )

    @staticmethod
    def curate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """Remove unwanted metadata keys."""
        for key in ["doc_id", "window", "original_text"]:
            metadata.pop(key, None)
        return metadata
    
    @staticmethod
    def from_document(document: Document) -> "ConversationSummary":
        # Extract doc_id from document
        doc_id = None
        if hasattr(document, 'doc_id') and document.doc_id:
            doc_id = document.doc_id
        elif document.metadata and 'doc_id' in document.metadata and document.metadata['doc_id']:
            doc_id = document.metadata['doc_id']
        elif document.metadata and 'document_id' in document.metadata and document.metadata['document_id']:
            doc_id = document.metadata['document_id']
        
        if not doc_id:
            doc_id = str(uuid.uuid4())
        
        document.doc_id = doc_id
        if not document.metadata:
            document.metadata = {}
        document.metadata["doc_id"] = doc_id
        document.metadata["document_id"] = doc_id
        
        return ConversationSummary(
            object="ingest.summary",
            summary_id=doc_id,
            doc_metadata=ConversationSummary.curate_metadata(document.metadata),
        )

class Chunk(BaseModel):
    object: Literal["context.chunk"] = "context.chunk"
    score: float = Field(examples=[0.023])
    document: ConversationSummary
    text: str = Field(examples=["User mentioned they want to build a RAG pipeline."])
    node_id: str | None = Field(default=None, examples=["node_id_123"])

    @classmethod
    def from_node(cls: type["Chunk"], node: NodeWithScore) -> "Chunk":
        doc_id = node.node.ref_doc_id if node.node.ref_doc_id is not None else "-"
        return cls(
            object="context.chunk",
            score=node.score or 0.0,
            document=ConversationSummary(
                object="ingest.summary",
                summary_id=doc_id,
                doc_metadata=node.metadata,
            ),
            text=node.get_content(),
            node_id=node.node.node_id,
        )
