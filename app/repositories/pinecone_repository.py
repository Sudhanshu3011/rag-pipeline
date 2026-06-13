from app.database.pinecone import index
from app.core.logger import get_logger
from app.core.exceptions import VectorStoreError

logger = get_logger(__name__)


class PineconeRepository:

    def upsert_vectors(
        self,
        vectors,
        namespace: str = None,
    ):
        """
        Upsert vectors to Pinecone under an optional namespace.
        """
        try:
            logger.info(
                "Upserting %d vectors to namespace '%s'", len(vectors), namespace
            )
            index.upsert(vectors=vectors, namespace=namespace)
            logger.info("Successfully stored vectors in Pinecone")
        except Exception as e:
            logger.exception("Pinecone upsert failed")
            raise VectorStoreError(str(e)) from e

    def query_vectors(
        self,
        vector: list[float] = None,
        sparse_vector: dict = None,
        top_k: int = 5,
        namespace: str = None,
    ) -> dict:
        """
        Query Pinecone for matching vectors within an optional namespace.
        """
        try:
            logger.info(
                "Querying Pinecone for top %d vectors in namespace '%s'",
                top_k,
                namespace,
            )

            kwargs = {
                "top_k": top_k,
                "include_metadata": True,
                "namespace": namespace,
            }
            if vector is not None:
                kwargs["vector"] = vector
            if sparse_vector is not None:
                kwargs["sparse_vector"] = sparse_vector

            response = index.query(**kwargs)
            return response
        except Exception as e:
            logger.exception("Pinecone query failed")
            raise VectorStoreError(str(e)) from e
