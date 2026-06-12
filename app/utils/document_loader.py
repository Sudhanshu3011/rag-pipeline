from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)

from app.core.logger import get_logger
from app.core.exceptions import DocumentLoadingError

logger = get_logger(__name__)


def load_document(file_path: str):

    try:

        extension = Path(file_path).suffix.lower()

        logger.info("Loading document: %s", file_path)

        if extension == ".pdf":
            loader = PyPDFLoader(file_path)

        elif extension == ".txt":
            loader = TextLoader(file_path)

        elif extension == ".docx":
            loader = Docx2txtLoader(file_path)

        else:
            raise ValueError(f"Unsupported file type: {extension}")

        documents = loader.load()

        logger.info("Successfully loaded %d documents", len(documents))

        return documents

    except Exception as e:

        logger.exception("Failed to load document")

        raise DocumentLoadingError(str(e)) from e
