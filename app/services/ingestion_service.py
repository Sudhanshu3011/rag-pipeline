import uuid
import os
import re

from app.utils.document_loader import load_document
from app.utils.text_processor import preprocess_documents
from app.utils.chunker import chunk_documents
from app.utils.embeddings import EmbeddingService, SparseEmbeddingService
from app.repositories.pinecone_repository import PineconeRepository

from app.core.logger import get_logger

logger = get_logger(__name__)


class IngestionService:

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.sparse_embedding_service = SparseEmbeddingService()
        self.pinecone_repository = PineconeRepository()

    def ingest_document(
        self,
        file_path: str,
        document_id: str = None,
        original_filename: str = None,
    ) -> str:
        """
        Ingest a document by chunking, generating dense and sparse embeddings,
        saving the document-specific BM25 encoder, and storing the vectors in Pinecone under the document's namespace.
        """

        if not document_id:
            filename_to_use = original_filename or os.path.basename(file_path)
            name_clean = re.sub(
                r"[^a-zA-Z0-9_\-]", "_", os.path.splitext(filename_to_use)[0]
            )
            document_id = f"doc_{uuid.uuid4().hex[:8]}_{name_clean.lower()}"

        logger.info(
            "Starting ingestion for %s (document_id: %s)", file_path, document_id
        )

        documents = load_document(file_path)
        documents = preprocess_documents(documents)
        chunks = chunk_documents(documents)

        logger.info("Created %d chunks", len(chunks))
        texts = [chunk.page_content for chunk in chunks]

        # Generate dense and sparse embeddings
        embeddings = self.embedding_service.embed_documents(texts)
        sparse_embeddings = self.sparse_embedding_service.embed_documents(texts)

        vectors = []
        for chunk, embedding, sparse_embedding in zip(
            chunks, embeddings, sparse_embeddings
        ):
            page = chunk.metadata.get("page")
            chunk_id = chunk.metadata.get("chunk_id") or str(uuid.uuid4())
            metadata = {
                "text": chunk.page_content,
                "file_name": original_filename or os.path.basename(file_path),
                "chunk_id": chunk_id,
                "document_id": document_id,
            }
            if page is not None:
                metadata["page"] = page

            vectors.append(
                {
                    "id": chunk_id,
                    "values": embedding,
                    "sparse_values": sparse_embedding,
                    "metadata": metadata,
                }
            )

        # Store vectors in Pinecone partitioned under the namespace `document_id`
        self.pinecone_repository.upsert_vectors(vectors, namespace=document_id)

        logger.info("Ingestion completed successfully for document_id: %s", document_id)
        return document_id
