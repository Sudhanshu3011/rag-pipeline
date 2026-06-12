import uuid

from app.utils.document_loader import load_document
from app.utils.text_processor import preprocess_documents
from app.utils.chunker import chunk_documents
from app.utils.embeddings import EmbeddingService
from app.repositories.pinecone_repository import PineconeRepository

from app.core.logger import get_logger

logger = get_logger(__name__)


class IngestionService:

    def __init__(self):

        self.pinecone_repository = PineconeRepository()
        self.embedding_service = EmbeddingService()

    def ingest_document(
        self,
        file_path: str,
    ):

        logger.info("Starting ingestion for %s", file_path)

        documents = load_document(file_path)

        documents = preprocess_documents(documents)

        chunks = chunk_documents(documents)

        logger.info("Created %d chunks", len(chunks))

        texts = [chunk.page_content for chunk in chunks]

        embeddings = self.embedding_service.embed_documents(texts)

        vectors = []

        for chunk, embedding in zip(chunks, embeddings):

            vectors.append(
                {
                    "id": str(uuid.uuid4()),
                    "values": embedding,
                    "metadata": {
                        "text": chunk.page_content,
                        **chunk.metadata,
                    },
                }
            )

        self.pinecone_repository.upsert_vectors(vectors)

        logger.info("Ingestion completed successfully")
