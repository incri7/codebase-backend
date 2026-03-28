import logging
from typing import Any, List, Optional
from llama_index.core.tools import BaseTool, ToolMetadata
from app.components.vector_store.vector_store_component import VectorStoreComponent
from app.server.chat.model import ContextFilter

logger = logging.getLogger(__name__)

class MemoryTool(BaseTool):
    """Tool to search past conversation summaries."""
    
    _index: Any
    _vector_store_component: VectorStoreComponent
    _llm: Any
    _verbose: bool
    _metadata: ToolMetadata
    
    def __init__(
        self,
        index: Any,
        vector_store_component: VectorStoreComponent,
        llm: Any,
        verbose: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self._index = index
        self._vector_store_component = vector_store_component
        self._llm = llm
        self._verbose = verbose
        self._metadata = ToolMetadata(
            name="query_memory",
            description="Searches through past conversation summaries to find context for the current user's request. Use this when the user refers to a past session or you need history beyond the current chat.",
            fn_schema=None # LlamaIndex will infer or we can provide
        )
        
    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata
        
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)

    def call(self, query: str, **kwargs) -> Any:
        # Semantic search for summaries
        retriever = self._vector_store_component.get_retriever(
            index=self._index,
            similarity_top_k=5
        )
        nodes = retriever.retrieve(query)
        if not nodes:
            return "No relevant past memories found."
            
        response = "Found the following relevant memories from past conversations:\n\n"
        for i, node in enumerate(nodes, 1):
            source = node.metadata.get("file_name", "Past Conversation")
            response += f"Memory {i} (from {source}):\n{node.get_content()}\n\n"
        return response

    async def acall(self, query: str, **kwargs) -> Any:
        # Same as call but async
        retriever = self._vector_store_component.get_retriever(
            index=self._index,
            similarity_top_k=5
        )
        nodes = await retriever.aretrieve(query)
        if not nodes:
            return "No relevant past memories found."
            
        response = "Found the following relevant memories from past conversations:\n\n"
        for i, node in enumerate(nodes, 1):
            source = node.metadata.get("file_name", "Past Conversation")
            response += f"Memory {i} (from {source}):\n{node.get_content()}\n\n"
        return response
