import logging
from typing import Any, List, Optional
from llama_index.core.tools import BaseTool, ToolMetadata
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.prompts.base import PromptTemplate
from llama_index.core import get_response_synthesizer
from app.server.chat.prompts import ENHANCED_QA_TEMPLATE

logger = logging.getLogger(__name__)

class DocumentSummaryTool(BaseTool):
    """Tool to generate a summary of a specific document."""
    
    def __init__(
        self,
        index: VectorStoreIndex,
        llm: Any,
        node_store_component: Any,
        vector_store_component: Any,
        file_name: str,
        callback_manager: Optional[Any] = None,
        tool_name_prefix: str = "summary",
        citation_format: str = "[Document: {file_name}, Page {page}]",
        similarity_top_k: int = 10,
        verbose: bool = False,
    ):
        sanitized_name = "".join(c if c.isalnum() else "_" for c in file_name).lower()
        tool_name = f"{tool_name_prefix}_{sanitized_name}"
        
        super().__init__()
        self._metadata = ToolMetadata(
            name=tool_name,
            description=f"Generate a comprehensive summary of the document '{file_name}'. Use this ONLY when the user asks for a summary of this document."
        )

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)
        self._index = index
        self._file_name = file_name
        self._llm = llm
        self._node_store = node_store_component
        self._vector_store_component = vector_store_component
        self._callback_manager = callback_manager
        self._similarity_top_k = similarity_top_k
        self._verbose = verbose
        
        self._query_engine = self._create_query_engine()

    def _create_query_engine(self):
        from app.server.chat.model import ContextFilter
        retriever = self._vector_store_component.get_retriever(
            index=self._index,
            context_filter=ContextFilter(file_name=self._file_name),
            similarity_top_k=self._similarity_top_k,
        )
        
        # summary_template = "Summarize the document '{file_name}' as requested by the user: {summarization_prompt_placeholder}"
        
        response_synthesizer = get_response_synthesizer(
            response_mode="tree_summarize",
            llm=self._llm,
            text_qa_template=PromptTemplate(ENHANCED_QA_TEMPLATE),
            callback_manager=self._callback_manager
        )
        
        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
            callback_manager=self._callback_manager
        )

    def call(self, input: str = "summary", **kwargs) -> Any:
        return self._query_engine.query(f"Provide a summary for document {self._file_name}")

    async def acall(self, input: str = "summary", **kwargs) -> Any:
        return await self._query_engine.aquery(f"Provide a summary for document {self._file_name}")
