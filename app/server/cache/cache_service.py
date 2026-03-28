import logging
from typing import Any, Dict, Optional
from injector import inject, singleton

logger = logging.getLogger(__name__)

@singleton
class CacheService:
    @inject
    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}
        logger.info("Simple CacheService initialized")

    def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key)

    def set(self, key: str, value: Any) -> None:
        self._cache[key] = value

    def clear_cache(self) -> bool:
        self._cache.clear()
        return True

    def health_check(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "type": "in-memory",
            "items": len(self._cache)
        }
