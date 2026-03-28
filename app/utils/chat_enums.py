from enum import Enum


class ChatMode(Enum):
    UNIFIED = "unified"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    ARCHIVED = "archived"
