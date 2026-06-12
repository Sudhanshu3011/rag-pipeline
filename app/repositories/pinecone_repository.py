from app.database.pinecone import index

from app.core.logger import get_logger
from app.core.exceptions import VectorStoreError

logger = get_logger(__name__)


class PineconeRepository:

    def upsert_vectors(
        self,
        vectors,
    ):

        try:

            logger.info("Upserting %d vectors", len(vectors))

            index.upsert(vectors=vectors)

            logger.info("Successfully stored vectors")

        except Exception as e:

            logger.exception("Pinecone upsert failed")

            raise VectorStoreError(str(e)) from e
