import json
import logging
import os
import time
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from threading import RLock
from injector import inject, singleton
from llama_index.core.llms import ChatMessage, MessageRole

from app.utils.chat_enums import SessionStatus
from app.settings.settings import Settings

logger = logging.getLogger(__name__)

class SessionMetadata(BaseModel):
    conversation_id: str
    status: SessionStatus = SessionStatus.ACTIVE
    last_active: float = Field(default_factory=time.time)
    message_count: int = 0
    messages: List[Dict[str, Any]] = []
    useful_flag: bool = False

@singleton
class SessionStore:
    @inject
    def __init__(self, settings: Settings):
        self.settings = settings
        self.persist_path = os.path.join("local_data", "sessions.json")
        self._sessions: Dict[str, SessionMetadata] = {}
        self._lock = RLock()
        self._load_sessions()

    def _load_sessions(self):
        """Load sessions from persistent storage."""
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r") as f:
                    data = json.load(f)
                    for cid, meta in data.items():
                        self._sessions[cid] = SessionMetadata(**meta)
                logger.info(f"Loaded {len(self._sessions)} sessions from {self.persist_path}")
            except Exception as e:
                logger.error(f"Failed to load sessions: {e}")

    def _save_sessions(self):
        """Save sessions to persistent storage."""
        os.makedirs(os.path.dirname(self.persist_path), exist_ok=True)
        try:
            with open(self.persist_path, "w") as f:
                data = {cid: meta.model_dump() for cid, meta in self._sessions.items()}
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save sessions: {e}")

    def get_session(self, conversation_id: str) -> SessionMetadata:
        with self._lock:
            if conversation_id not in self._sessions:
                self._sessions[conversation_id] = SessionMetadata(conversation_id=conversation_id)
            return self._sessions[conversation_id]

    def update_session(self, conversation_id: str, messages: List[ChatMessage], status: Optional[SessionStatus] = None):
        with self._lock:
            session = self.get_session(conversation_id)
            session.messages = [{"role": m.role.value, "content": m.content} for m in messages]
            session.message_count = len(messages)
            session.last_active = time.time()
            if status:
                session.status = status
            self._save_sessions()

    def set_status(self, conversation_id: str, status: SessionStatus):
        with self._lock:
            session = self.get_session(conversation_id)
            session.status = status
            self._save_sessions()

    def list_sessions(self, status: Optional[SessionStatus] = None) -> List[SessionMetadata]:
        with self._lock:
            if status:
                return [s for s in self._sessions.values() if s.status == status]
            return list(self._sessions.values())
            
    def get_all_sessions(self) -> Dict[str, SessionMetadata]:
        with self._lock:
            return self._sessions.copy()
