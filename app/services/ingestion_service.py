import uuid
import os

from app.utils.document_loader import load_document
from app.utils.chunker import chunk_documents
from app.utils.embeddings import EmbeddingService
from app.repositories.local_repository import LocalRepository

from app.core.logger import get_logger

logger = get_logger(__name__)


class IngestionService:

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.local_repository = LocalRepository()

    def ingest_document(
        self,
        file_path: str,
        document_id: str = None,
        original_filename: str = None,
    ) -> str:
        """
        Ingest a document by chunking and indexing in the local FAISS database.
        """

        if not document_id:
            document_id = f"doc_{uuid.uuid4().hex}"

        logger.info(
            "Starting ingestion for %s (document_id: %s)", file_path, document_id
        )

        documents = load_document(file_path)
        chunks = chunk_documents(documents)

        logger.info("Created %d chunks", len(chunks))

        # Add unique metadata to each chunk
        for chunk in chunks:
            page = chunk.metadata.get("page")
            chunk_id = chunk.metadata.get("chunk_id") or str(uuid.uuid4())
            chunk.metadata.update(
                {
                    "file_name": original_filename or os.path.basename(file_path),
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                }
            )
            if page is not None:
                chunk.metadata["page"] = page

        # Save indices locally
        self.local_repository.save_indices(
            document_id=document_id,
            documents=chunks,
            embedding_service=self.embedding_service,
        )

        logger.info("Ingestion completed successfully for document_id: %s", document_id)
        return document_id
