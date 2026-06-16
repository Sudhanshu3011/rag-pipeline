from fastapi import APIRouter
from app.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health")
async def health_check():
    """
    Check the service health.
    """
    logger.info("Health check passed")
    return {
        "status": "healthy",
    }
