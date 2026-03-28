from typing import List, Any
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, field_validator
from starlette.responses import StreamingResponse
from llama_index.core.llms import ChatMessage, MessageRole

from app.utils.chat_enums import ChatMode
from app.server.chat.chat_service import ChatService
from app.server.chat.model import (
    OpenAICompletion,
    OpenAIMessage,
    ContextFilter,
    to_openai_response,
    to_openai_sse_stream,
)

chat_router = APIRouter(prefix="/v1", tags=["Contextual Completions"])

class ChatBody(BaseModel):
    messages: list[OpenAIMessage]
    conversation_id: str | None = None
    context_filter: ContextFilter | None = None
    include_sources: bool = True
    stream: bool = False

    @field_validator('messages')
    @classmethod
    def validate_messages(cls, v):
        if not v:
            raise ValueError("Messages list cannot be empty")
        return v

@chat_router.post(
    "/chat/completions",
    response_model=None,
    responses={200: {"model": OpenAICompletion}},
)
async def chat_completion(
    request: Request, body: ChatBody
) -> OpenAICompletion | StreamingResponse:
    """Given a list of messages comprising a conversation, return a response."""
    service = request.state.injector.get(ChatService)

    all_messages = [
        ChatMessage(content=m.content, role=MessageRole(m.role)) for m in body.messages
    ]
    
    if body.stream:
        completion_gen = await service.stream_chat(
            messages=all_messages,
            conversation_id=body.conversation_id,
            context_filter=body.context_filter,
        )
        return StreamingResponse(
            to_openai_sse_stream(
                completion_gen.response,
                completion_gen.sources if body.include_sources else None,
            ),
            media_type="text/event-stream",
        )
    else:
        completion = await service.chat(
            messages=all_messages,
            conversation_id=body.conversation_id,
            context_filter=body.context_filter,
        )
        return to_openai_response(
            completion.response, completion.sources if body.include_sources else None
        )