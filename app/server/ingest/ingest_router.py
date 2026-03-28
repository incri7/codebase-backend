import logging
from typing import Any, Literal, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.server.ingest.ingest_service import IngestService, ChunkingStrategy
from app.server.ingest.model import ConversationSummary

ingest_router = APIRouter(prefix="/v1", tags=["Conversation Summaries"])

logger = logging.getLogger(__name__)

class IngestSummaryBody(BaseModel):
    conversation_id: str = Field(examples=["conv-4869-81cc"])
    summary_text: str = Field(examples=["User mentioned they want a minimalist UI."])
    metadata: Optional[dict[str, Any]] = None
    chunk_size: int = Field(512, ge=100, le=2048)
    chunk_overlap: int = Field(100, ge=0, le=512)
    strategy: ChunkingStrategy = Field(default=ChunkingStrategy.RECURSIVE)

class IngestResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str = Field(default="ai-platform")
    data: list[ConversationSummary]

@ingest_router.post("/ingest/summary", response_model=IngestResponse)
async def ingest_summary(request: Request, body: IngestSummaryBody) -> IngestResponse:
    """Ingests a conversation summary into the vector store memory."""
    service = request.state.injector.get(IngestService)
    if not body.conversation_id:
        raise HTTPException(400, "No conversation_id provided")
    
    # Store the conversation_id inside the metadata
    meta = body.metadata or {}
    meta["conversation_id"] = body.conversation_id
    
    ingested_summaries = await service.ingest_text(
        conversation_id=body.conversation_id, 
        text=body.summary_text, 
        metadata=meta,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
        strategy=body.strategy
    )
    return IngestResponse(object="list", data=ingested_summaries)

@ingest_router.get("/ingest/list", response_model=IngestResponse)
def list_ingested(request: Request) -> IngestResponse:
    """Lists all ingested conversation summaries and their metadata."""
    service = request.state.injector.get(IngestService)
    ingested_summaries = service.list_ingested()
    return IngestResponse(object="list", data=ingested_summaries)

@ingest_router.delete("/ingest/{summary_id}")
async def delete_ingested(request: Request, summary_id: str) -> None:
    """Deletes a conversation summary from the vector store memory by its summary_id."""
    service = request.state.injector.get(IngestService)
    await service.delete(summary_id)

class IngestChatBody(BaseModel):
    conversation_id: str = Field(examples=["conv-4869-81cc"])

@ingest_router.post("/ingest/chat")
async def ingest_chat(request: Request, body: IngestChatBody) -> Any:
    """Manually triggers summarization and ingestion for a specific chat session."""
    from app.server.chat.session_store import SessionStore
    from app.server.chat.chat_service import ChatService
    from app.server.agents.memory_worker import MemoryWorker
    from app.components.llm.llm_component import LLMComponent
    from app.settings.settings import Settings

    session_store = request.state.injector.get(SessionStore)
    ingest_service = request.state.injector.get(IngestService)
    llm_component = request.state.injector.get(LLMComponent)
    settings = request.state.injector.get(Settings)
    
    session = session_store.get_session(body.conversation_id)
    if not session or not session.messages:
        raise HTTPException(404, "Conversation not found or empty")
    
    worker = MemoryWorker(session_store, ingest_service, llm_component, settings)
    summary = await worker._generate_summary(session)
    
    await ingest_service.ingest_conversation_summary(
        text=summary,
        conversation_id=body.conversation_id,
        metadata={
            "conversation_id": body.conversation_id,
            "source_type": "manual_summary",
            "manual": True
        }
    )
    return {"status": "success", "summary_preview": summary[:100] + "..."}
