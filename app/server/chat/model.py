from typing import Literal, Optional, Any, Union, AsyncIterator, Iterator
from pydantic import BaseModel, Field
import uuid
import time
from llama_index.core.llms import ChatResponse, CompletionResponse
from app.server.ingest.model import Chunk

class ContextFilter(BaseModel):
    docs_ids: Optional[list[str]] = Field(
        default=None,
        examples=[["c202d5e6-7b69-4869-81cc-dd574ee8ee11"]],
    )

class OpenAIMessage(BaseModel):
    role: Literal["assistant", "system", "user"] = Field(default="user")
    content: str | None
    image: str | None = None

class OpenAIDelta(BaseModel):
    content: str | None = None

class OpenAIChoice(BaseModel):
    finish_reason: str | None = Field(examples=["stop"])
    delta: OpenAIDelta | None = None
    message: OpenAIMessage | None = None
    sources: list[Chunk] | None = None

class OpenAICompletion(BaseModel):
    id: str
    object: Literal["completion", "completion.chunk"] = Field(default="completion")
    created: int = Field(..., examples=[1623340000])
    model: str = Field(default="ai-platform")
    choices: list[OpenAIChoice]

    @classmethod
    def from_text(
        cls,
        text: str | None,
        finish_reason: str | None = None,
        sources: list[Chunk] | None = None,
    ) -> "OpenAICompletion":
        return OpenAICompletion(
            id=str(uuid.uuid4()),
            object="completion",
            created=int(time.time()),
            model="ai-platform",
            choices=[
                OpenAIChoice(
                    message=OpenAIMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                    sources=sources,
                )
            ],
        )

    @classmethod
    def json_from_delta(
        cls,
        *,
        text: str | None = None,
        finish_reason: str | None = None,
        sources: list[Chunk] | None = None,
    ) -> str:
        chunk = OpenAICompletion(
            id=str(uuid.uuid4()),
            object="completion.chunk",
            created=int(time.time()),
            model="ai-platform",
            choices=[
                OpenAIChoice(
                    delta=OpenAIDelta(content=text),
                    finish_reason=finish_reason,
                    sources=sources,
                )
            ],
        )
        return chunk.model_dump_json()

def to_openai_response(
    response: str | ChatResponse, sources: list[Chunk] | None = None
) -> OpenAICompletion:
    if isinstance(response, ChatResponse):
        return OpenAICompletion.from_text(response.message.content, finish_reason="stop", sources=sources)
    else:
        return OpenAICompletion.from_text(response, finish_reason="stop", sources=sources)

async def to_openai_sse_stream(
    response_generator: Union[AsyncIterator[Any], Iterator[Any]],
    sources: list[Chunk] | None = None,
) -> AsyncIterator[str]:
    for response in response_generator:
        if isinstance(response, (CompletionResponse, ChatResponse)):
            yield f"data: {OpenAICompletion.json_from_delta(text=response.delta)}\n\n"
        else:
            yield f"data: {OpenAICompletion.json_from_delta(text=str(response), sources=sources)}\n\n"
    yield f"data: {OpenAICompletion.json_from_delta(text='', finish_reason='stop')}\n\n"
    yield "data: [DONE]\n\n"
