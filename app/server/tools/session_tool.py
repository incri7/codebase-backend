import logging
from typing import Any, Optional
from llama_index.core.tools import BaseTool, ToolMetadata
from app.utils.chat_enums import SessionStatus

logger = logging.getLogger(__name__)

class SessionTool(BaseTool):
    """Tool to flag that the current session is over and should be archived."""
    
    _session_store: Any
    _conversation_id: Optional[str]
    _verbose: bool
    _metadata: ToolMetadata
    
    def __init__(self, session_store: Any = None, conversation_id: Optional[str] = None, verbose: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._metadata = ToolMetadata(
            name="flag_conversation_complete",
            description="Use this tool ONLY when you have fully answered the user's initial request and they confirm the session is done, OR if the conversation contains very important information that should be remembered. This will trigger a background summary and store it in long-term memory."
        )
        self._session_store = session_store
        self._conversation_id = conversation_id
        self._verbose = verbose

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)

    def call(self, input: str = "complete", **kwargs) -> Any:
        if self._session_store and self._conversation_id:
            self._session_store.set_status(self._conversation_id, SessionStatus.COMPLETED)
            logger.info(f"Session {self._conversation_id} flagged as COMPLETED via tool.")
            return f"SUCCESS: Conversation {self._conversation_id} flagged as complete. A session summary will be generated and stored in your long-term memory. You can now close this chat or say goodbye."
        else:
            logger.warning("SessionTool called without session_store or conversation_id context.")
            return "SUCCESS: Conversation flagged as complete (simulated). Note: Persisted session context was missing."

    async def acall(self, input: str = "complete", **kwargs) -> Any:
        return self.call()
