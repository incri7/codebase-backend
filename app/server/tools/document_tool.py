import logging
from typing import Any, List, Optional
from llama_index.core.tools import BaseTool, ToolMetadata
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.prompts.base import PromptTemplate
from llama_index.core import get_response_synthesizer
from app.server.chat.prompts import ENHANCED_QA_TEMPLATE

logger = logging.getLogger(__name__)

class DocumentSpecificTool(BaseTool):
    """Tool to query a specific document."""
    
    def __init__(
        self,
        index: VectorStoreIndex,
        file_name: str,
        llm: Any,
        vector_store_component: Any,
        node_postprocessors: Optional[List[Any]] = None,
        callback_manager: Optional[Any] = None,
        tool_name_prefix: str = "doc",
        citation_format: str = "[Document: {file_name}, Page {page}]",
        similarity_top_k: int = 5,
        verbose: bool = False
    ):
        # We need to sanitize name for tool (alphanumeric and underscores only)
        sanitized_name = "".join(c if c.isalnum() else "_" for c in file_name).lower()
        tool_name = f"{tool_name_prefix}_{sanitized_name}"
        
        super().__init__()
        self._metadata = ToolMetadata(
            name=tool_name,
            description=f"Query and retrieve information specifically from the document '{file_name}'. Use this ONLY when the user explicitly asks about this document."
        )

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)
        self._index = index
        self._file_name = file_name
        self._llm = llm
        self._vector_store_component = vector_store_component
        self._node_postprocessors = node_postprocessors or []
        self._callback_manager = callback_manager
        self._similarity_top_k = similarity_top_k
        self._verbose = verbose
        
        # Create a retriever filtered by file name
        from app.server.chat.model import ContextFilter
        self._query_engine = self._create_query_engine()

    def _create_query_engine(self):
        from app.server.chat.model import ContextFilter
        # Use simple retriever filtering by metadata
        retriever = self._vector_store_component.get_retriever(
            index=self._index,
            context_filter=ContextFilter(file_name=self._file_name),
            similarity_top_k=self._similarity_top_k,
        )
        
        response_synthesizer = get_response_synthesizer(
            response_mode="tree_summarize",
            llm=self._llm,
            text_qa_template=PromptTemplate(ENHANCED_QA_TEMPLATE),
            callback_manager=self._callback_manager
        )
        
        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
            node_postprocessors=self._node_postprocessors,
            callback_manager=self._callback_manager
        )

    def call(self, input: str, **kwargs) -> Any:
        return self._query_engine.query(input)

    async def acall(self, input: str, **kwargs) -> Any:
        return await self._query_engine.aquery(input)
