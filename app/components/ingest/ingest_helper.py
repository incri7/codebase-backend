import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
from llama_index.core.readers import StringIterableReader
from llama_index.core.readers.base import BaseReader
from llama_index.core.readers.json import JSONReader
from llama_index.core.schema import Document

logger = logging.getLogger(__name__)


# Inspired by the `llama_index.core.readers.file.base` module
def _try_loading_included_file_formats() -> dict[str, type[BaseReader]]:
    # We only keep the basic JSON reader if needed, but the primary target
    # is local text/markdown for conversation summaries.
    default_file_reader_cls: dict[str, type[BaseReader]] = {
        ".json": JSONReader,
    }
    return default_file_reader_cls


# Patching the default file reader to support other file types
FILE_READER_CLS = _try_loading_included_file_formats()


class IngestionHelper:
    """Helper class to transform a file into a list of documents.

    This class should be used to transform a file into a list of documents.
    These methods are thread-safe (and multiprocessing-safe).
    """

    @staticmethod
    async def transform_file_into_documents(
        file_name: str, file_data: Path, file_metadata: dict[str, Any] | None = None
    ) -> list[Document]:
        documents = await IngestionHelper._load_file_to_documents(file_name, file_data)
        for document in documents:
            # Ensure document has a valid doc_id
            if not hasattr(document, 'doc_id') or document.doc_id is None:
                # Generate a new doc_id if one doesn't exist
                import uuid
                document.doc_id = str(uuid.uuid4())
            
            # Sync LlamaIndex document id_ with our doc_id
            document.id_ = document.doc_id
            
            # Make sure the doc_id is in the document's metadata
            if not document.metadata:
                document.metadata = {}
            document.metadata["doc_id"] = document.doc_id
            document.metadata["document_id"] = document.doc_id
            
            # Update with provided metadata
            document.metadata.update(file_metadata or {})
            document.metadata["file_name"] = file_name
            document.metadata["ingestion_time"] = datetime.now(timezone.utc).isoformat()
                
        # Apply metadata exclusion rules (handles excluded_embed/llm_metadata_keys)
        IngestionHelper._exclude_metadata(documents)
        return documents

    @staticmethod
    async def _load_file_to_documents(file_name: str, file_data: Path) -> list[Document]:
        logger.debug("Transforming file_name=%s into documents (Text Only)", file_name)
        extension = Path(file_name).suffix
        reader_cls = FILE_READER_CLS.get(extension)
        
        # If it's a known format like JSON, use its specialized reader
        if reader_cls is not None:
            logger.debug("Specific reader found for extension=%s", extension)
            reader = reader_cls()
            if hasattr(reader, 'aload_data'):
                return await reader.aload_data(file_data)
            else:
                import asyncio
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, reader.load_data, file_data)
        
        # Default to plain text reader (Used for conversation summaries)
        try:
            logger.debug("Using default string reader for %s", file_name)
            string_reader = StringIterableReader()
            # Read the file content as text
            content = file_data.read_text(encoding='utf-8', errors='ignore')
            return string_reader.load_data([content])
        except Exception as e:
            logger.error(
                "Failed to read file_name=%s as plain text: %s",
                file_name,
                str(e)
            )
            raise ValueError(
                f"Failed to read '{file_name}' as plain text for ingestion"
            ) from e

    @staticmethod
    def _exclude_metadata(documents: list[Document]) -> None:
        logger.debug("Excluding metadata from count=%s documents", len(documents))
        for document in documents:
            # Ensure doc_id is always available in metadata for tracking
            if hasattr(document, 'doc_id') and document.doc_id:
                document.metadata["doc_id"] = document.doc_id
                document.metadata["document_id"] = document.doc_id
            # We don't want the Embeddings search to receive this metadata
            excluded_embed_keys = ["doc_id", "document_id", "page_map", "file_path_absolute", "file_path_relative", "text_locations", "enhanced_pdf_path"]
            for key in excluded_embed_keys:
                if key not in document.excluded_embed_metadata_keys:
                    document.excluded_embed_metadata_keys.append(key)
            # We don't want the LLM to receive these metadata in the context
            excluded_llm_keys = ["doc_id", "document_id", "file_path", "filename", "chunk_info", "page_map", "file_path_absolute", "file_path_relative", "text_locations", "enhanced_pdf_path"]
            for key in excluded_llm_keys:
                if key not in document.excluded_llm_metadata_keys:
                    document.excluded_llm_metadata_keys.append(key)
