from pinecone import Pinecone
from app.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

pc = Pinecone(api_key=settings.PINECONE_API_KEY)

logger.info("Connecting to Pinecone index: '%s'", settings.PINECONE_INDEX_NAME)
index = pc.Index(settings.PINECONE_INDEX_NAME)
