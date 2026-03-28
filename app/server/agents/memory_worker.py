import asyncio
import logging
import time
from typing import List
from llama_index.core.llms import ChatMessage, MessageRole
from app.server.chat.chat_service import ChatService
from app.server.ingest.ingest_service import IngestService
from app.server.chat.session_store import SessionStore, SessionMetadata
from app.utils.chat_enums import SessionStatus
from app.settings.settings import Settings
from app.components.llm.llm_component import LLMComponent
from app.server.chat.prompts import CONVERSATION_SUMMARY_PROMPT

logger = logging.getLogger(__name__)

class MemoryWorker:
    def __init__(
        self, 
        session_store: SessionStore, 
        ingest_service: IngestService, 
        llm_component: LLMComponent,
        settings: Settings
    ):
        self.session_store = session_store
        self.ingest_service = ingest_service
        self.llm = llm_component.llm
        self.settings = settings
        self.inactivity_threshold = 1800  # 30 minutes in seconds
        self._is_running = False

    async def run(self):
        """Main loop for the background worker."""
        self._is_running = True
        logger.info("Memory Worker background process started.")
        
        while self._is_running:
            try:
                await self._process_sessions()
            except Exception as e:
                logger.error(f"Error in Memory Worker loop: {e}", exc_info=True)
            
            # Check every 60 seconds
            await asyncio.sleep(60)

    async def _process_sessions(self):
        """Scan and process sessions for summarization."""
        sessions = self.session_store.get_all_sessions()
        now = time.time()
        
        for cid, session in sessions.items():
            # Trigger 1: Flagged as COMPLETED by agent/tool
            # Trigger 2: Inactive for more than threshold
            is_inactive = (now - session.last_active) > self.inactivity_threshold
            
            if session.status == SessionStatus.COMPLETED or (session.status == SessionStatus.ACTIVE and is_inactive):
                if session.message_count < 2:
                    # Skip sessions with no real conversation (e.g. just one greeting)
                    self.session_store.set_status(cid, SessionStatus.ARCHIVED)
                    continue

                logger.info(f"Processing session {cid} for memory ingestion (Reason: {session.status if session.status == SessionStatus.COMPLETED else 'Inactivity'})")
                
                try:
                    # 1. Generate Summary
                    summary = await self._generate_summary(session)
                    
                    # 2. Ingest Summary
                    metadata = {
                        "conversation_id": cid,
                        "source_type": "conversation_summary",
                        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "original_message_count": session.message_count
                    }
                    
                    await self.ingest_service.ingest_conversation_summary(
                        text=summary,
                        conversation_id=cid,
                        metadata=metadata
                    )
                    
                    # 3. Mark as ARCHIVED
                    self.session_store.set_status(cid, SessionStatus.ARCHIVED)
                    logger.info(f"Successfully archived session {cid} to long-term memory.")
                    
                except Exception as e:
                    logger.error(f"Failed to process session {cid}: {e}")

    async def _generate_summary(self, session: SessionMetadata) -> str:
        """Use LLM (Agent 2) to generate a structured summary of the conversation."""
        
        formatted_history = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in session.messages])
        
        prompt = CONVERSATION_SUMMARY_PROMPT.format(history=formatted_history)
        
        response = await self.llm.acomplete(prompt)
        return str(response)

# Entry point for the worker
async def start_memory_worker(injector):
    session_store = injector.get(SessionStore)
    ingest_service = injector.get(IngestService)
    llm_component = injector.get(LLMComponent)
    settings = injector.get(Settings)
    
    worker = MemoryWorker(session_store, ingest_service, llm_component, settings)
    await worker.run()
