from fastapi import APIRouter
from app.database.pinecone import index
from app.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health")
async def health_check():
    """
    Check the service health and Pinecone database connectivity, returning active document_ids.
    """
    try:
        stats = index.describe_index_stats()
        total_vectors = stats.get("total_vector_count", 0)
        document_ids = list(stats.get("namespaces", {}).keys())
        logger.info("Health check passed. Pinecone total vectors: %d", total_vectors)
        return {
            "status": "healthy",
            "pinecone": {
                "connected": True,
                "total_vector_count": total_vectors,
                "document_ids": document_ids
            }
        }
    except Exception as e:
        logger.error("Health check failed - Pinecone unreachable: %s", e)
        return {
            "status": "unhealthy",
            "pinecone": {
                "connected": False,
                "error": str(e)
            }
        }
