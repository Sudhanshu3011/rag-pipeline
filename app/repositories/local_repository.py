import os
import json
from datetime import datetime
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from app.config import settings
from app.core.logger import get_logger
from app.core.exceptions import VectorStoreError

logger = get_logger(__name__)


class LocalRepository:
    def __init__(self):
        self.db_dir = settings.LOCAL_DB_DIR

    def _get_document_dir(self, document_id: str) -> str:
        return os.path.join(self.db_dir, document_id)

    def save_indices(
        self,
        document_id: str,
        documents: List[Document],
        embedding_service,
    ):
        """
        Builds and saves the FAISS (dense) index locally for the specified document_id.
        """
        try:
            doc_dir = self._get_document_dir(document_id)
            os.makedirs(doc_dir, exist_ok=True)
            logger.info("Saving indices for document '%s' in '%s'", document_id, doc_dir)

            # Build and save FAISS index
            logger.info("Building FAISS index for %d chunks", len(documents))
            faiss_index = FAISS.from_documents(documents, embedding_service)
            faiss_path = os.path.join(doc_dir, "faiss")
            faiss_index.save_local(faiss_path)
            logger.info("Successfully saved FAISS index to '%s'", faiss_path)

            # Save metadata file
            metadata_path = os.path.join(doc_dir, "metadata.json")
            file_name = documents[0].metadata.get("file_name", "Unknown") if documents else "Unknown"
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "document_id": document_id,
                        "file_name": file_name,
                        "chunk_count": len(documents),
                        "created_at": datetime.utcnow().isoformat(),
                    },
                    f,
                    indent=4,
                )
            logger.info("Successfully saved metadata to '%s'", metadata_path)

        except Exception as e:
            logger.exception("Failed to save local indices for document '%s'", document_id)
            raise VectorStoreError(f"Local storage save failed: {str(e)}") from e

    def load_faiss_index(self, document_id: str, embedding_service) -> FAISS:
        """
        Loads the FAISS index for the given document_id.
        """
        doc_dir = self._get_document_dir(document_id)
        faiss_path = os.path.join(doc_dir, "faiss")
        if not os.path.exists(faiss_path):
            raise VectorStoreError(f"FAISS index not found for document_id '{document_id}'")

        try:
            logger.info("Loading FAISS index from '%s'", faiss_path)
            return FAISS.load_local(
                faiss_path,
                embedding_service,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            logger.exception("Failed to load FAISS index for document '%s'", document_id)
            raise VectorStoreError(f"Failed to load FAISS index: {str(e)}") from e

    def delete_document(self, document_id: str):
        """
        Deletes the document directory (index, metadata, etc.) for the given document_id.
        """
        doc_dir = self._get_document_dir(document_id)
        if not os.path.exists(doc_dir):
            raise VectorStoreError(f"Document index not found for document_id '{document_id}'")
        try:
            import shutil
            shutil.rmtree(doc_dir)
            logger.info("Successfully deleted index files for document '%s'", document_id)
        except Exception as e:
            logger.exception("Failed to delete local index directory for document '%s'", document_id)
            raise VectorStoreError(f"Failed to delete document folder: {str(e)}") from e

    def list_documents(self) -> List[dict]:
        """
        List all ingested document IDs along with their original filenames.
        """
        if not os.path.exists(self.db_dir):
            return []

        documents = []
        for name in os.listdir(self.db_dir):
            path = os.path.join(self.db_dir, name)
            metadata_path = os.path.join(path, "metadata.json")
            if os.path.isdir(path) and os.path.exists(metadata_path):
                try:
                    with open(metadata_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        documents.append(meta)
                except Exception as e:
                    logger.warning("Failed to read metadata for %s: %s", name, e)
        return documents

