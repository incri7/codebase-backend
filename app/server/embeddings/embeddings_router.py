from typing import Literal
from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.server.embeddings.embeddings_service import (
    Embedding,
    EmbeddingsService,
)

embeddings_router = APIRouter(prefix="/v1", tags=["Embeddings"])

class EmbeddingsBody(BaseModel):
    input: str | list[str]

class EmbeddingsResponse(BaseModel):
    object: Literal["list"]
    model: str = "ai-platform"
    data: list[Embedding]

@embeddings_router.post("/embeddings")
def embeddings_generation(request: Request, body: EmbeddingsBody) -> EmbeddingsResponse:
    """Get a vector representation of a given input."""
    service = request.state.injector.get(EmbeddingsService)
    input_texts = body.input if isinstance(body.input, list) else [body.input]
    embeddings = service.texts_embeddings(input_texts)
    return EmbeddingsResponse(object="list", model="ai-platform", data=embeddings)
