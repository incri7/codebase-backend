import logging
from typing import Any, Dict
from fastapi import APIRouter, Depends, Request

from app.server.cache.cache_service import CacheService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/cache", tags=["Cache Management"])

@router.get("/health", response_model=Dict[str, Any])
def get_cache_health(request: Request) -> Dict[str, Any]:
    """Get the health status of the cache system."""
    cache_service = request.state.injector.get(CacheService)
    try:
        return cache_service.health_check()
    except Exception as e:
        return {"status": "error", "message": str(e)}

@router.post("/clear")
def clear_cache(request: Request) -> Dict[str, Any]:
    """Clear the application cache."""
    cache_service = request.state.injector.get(CacheService)
    try:
        success = cache_service.clear_cache()
        return {"status": "success" if success else "error"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
