import logging
import uuid
from injector import inject, singleton
from llama_index.core.indices import VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole 
from llama_index.core.storage import StorageContext
from llama_index.core.types import TokenGen, TokenAsyncGen
from pydantic import BaseModel

from app.utils.chat_enums import ChatMode
from app.components.llm.llm_component import LLMComponent
from app.components.embedding.embedding_component import EmbeddingComponent
from app.components.node_store.node_store_component import NodeStoreComponent
from app.components.vector_store.vector_store_component import VectorStoreComponent
from app.server.ingest.model import Chunk
from app.settings.settings import Settings
from app.server.chat.model import ContextFilter
from app.server.chat.agentic_tool import AgenticRAGEngine
from app.server.chat.session_store import SessionStore

logger = logging.getLogger(__name__)

class Completion(BaseModel):
    response: str
    sources: list[Chunk] | None = None

class CompletionGen(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    response: TokenGen | TokenAsyncGen
    sources: list[Chunk] | None = None

@singleton
class ChatService:
    @inject
    def __init__(
        self,
        settings: Settings,
        llm_component: LLMComponent,
        vector_store_component: VectorStoreComponent,
        embedding_component: EmbeddingComponent,
        node_store_component: NodeStoreComponent,
        session_store: SessionStore,
    ) -> None:
        self.settings = settings
        self.llm_component = llm_component
        self.embedding_component = embedding_component
        self.vector_store_component = vector_store_component
        self.session_store = session_store
        self.storage_context = StorageContext.from_defaults(
            vector_store=vector_store_component.vector_store,
            docstore=node_store_component.doc_store,
            index_store=node_store_component.index_store,
        )
        self.node_store_component = node_store_component
        self.index = VectorStoreIndex.from_vector_store(
            vector_store_component.vector_store,
            storage_context=self.storage_context,
            llm=llm_component.llm,
            embed_model=embedding_component.embedding_model,
        )

    def _get_unified_engine(self, conversation_id: str | None = None) -> AgenticRAGEngine:
        """Helper to create the unified silent engine."""
        return AgenticRAGEngine(
            llm=self.llm_component.llm,
            index=self.index,
            vector_store_component=self.vector_store_component,
            node_store_component=self.node_store_component,
            session_store=self.session_store,
            conversation_id=conversation_id,
            verbose=False, # SILENT by default
        )

    def _reconcile_history(self, conversation_id: str, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Merge stored session history with incoming messages to ensure context is maintained."""
        stored_session = self.session_store.get_session(conversation_id)
        if not stored_session or not stored_session.messages:
            return messages

        # Convert stored messages to ChatMessage objects
        stored_messages = [
            ChatMessage(role=MessageRole(m["role"]), content=m["content"])
            for m in stored_session.messages
        ]

        # If the client sends more than one message, they are likely managing history themselves
        if len(messages) > 1:
            # Check if our stored history is just a subset of what they sent
            return messages

        # If client sends only one message, it's the "new" turn. Prepend stored history if not already there.
        new_msg = messages[0]
        if stored_messages and stored_messages[-1].content == new_msg.content and stored_messages[-1].role == new_msg.role:
            return stored_messages
        
        return stored_messages + messages

    async def chat(
        self,
        messages: list[ChatMessage],
        conversation_id: str | None = None,
        context_filter: ContextFilter | None = None,
    ) -> Completion:
        # Track session ID
        cid = conversation_id or str(uuid.uuid4())
        
        # Load and merge history from session store if conversation_id provided
        full_messages = self._reconcile_history(cid, messages) if conversation_id else messages
        
        last_message = full_messages[-1].content if full_messages else ""
        chat_history = full_messages[:-1] if len(full_messages) > 1 else []
        
        # Update session with the merged history (including the new user message)
        self.session_store.update_session(cid, full_messages)
        
        chat_engine = self._get_unified_engine(conversation_id=cid)

        # Synchronous bridge for ReAct agent
        wrapped_response = chat_engine.chat(
            message=last_message,
            chat_history=chat_history,
        )
        
        # Capture assistant response in session
        full_messages = messages + [ChatMessage(role=MessageRole.ASSISTANT, content=wrapped_response.response)]
        self.session_store.update_session(cid, full_messages)
        
        sources = [Chunk.from_node(node) for node in wrapped_response.source_nodes]
        return Completion(response=wrapped_response.response, sources=sources)

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        conversation_id: str | None = None,
        context_filter: ContextFilter | None = None,
    ) -> CompletionGen:
        # Track session ID
        cid = conversation_id or str(uuid.uuid4())
        
        # Load and merge history from session store if conversation_id provided
        full_messages = self._reconcile_history(cid, messages) if conversation_id else messages
        
        last_message = full_messages[-1].content if full_messages else ""
        chat_history = full_messages[:-1] if len(full_messages) > 1 else []
        
        # Update session with the merged history (including the new user message)
        self.session_store.update_session(cid, full_messages)
        
        chat_engine = self._get_unified_engine(conversation_id=cid)

        # Start combined stream
        streaming_response = chat_engine.stream_chat(
            message=last_message,
            chat_history=chat_history,
        )
        
        # To capture the stream for the session store, we'd ideally need to wrap the generator
        # For now, we update it via the SessionStore when reasoning is complete
        # (The SessionStore logic can be expanded to hook into streaming_response.write_response_to_history)
        
        sources = []
        if hasattr(streaming_response, "source_nodes"):
            sources = [Chunk.from_node(node) for node in streaming_response.source_nodes]
            
        return CompletionGen(
            response=streaming_response.async_response_gen(),
            sources=sources
        )
