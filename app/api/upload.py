import os
import shutil
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from app.services.ingestion_service import IngestionService
from app.core.logger import get_logger
from app.core.exceptions import VectorStoreError

logger = get_logger(__name__)
router = APIRouter()

MAX_FILE_SIZE = 20 * 1024 * 1024


@router.post("/upload")
def upload_file(file: UploadFile = File(...)):
    """
    Upload a document (PDF, TXT, or DOCX). Enforces size/MIME limits, generates a unique
    document_id namespace, and processes ingestion in a non-blocking worker thread.
    """
    # Validate File Format & MIME type
    filename_lower = file.filename.lower()
    ext = os.path.splitext(filename_lower)[1]

    allowed_mime_types = {
        ".pdf": ["application/pdf"],
        ".txt": ["text/plain", "application/octet-stream"],
        ".docx": [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/octet-stream",
        ],
    }

    if ext not in allowed_mime_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(allowed_mime_types.keys())}",
        )

    content_type_base = (
        file.content_type.split(";")[0].strip() if file.content_type else ""
    )
    if content_type_base not in allowed_mime_types[ext]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid MIME type '{file.content_type}' for {ext} file.",
        )

    # Prevent Disk exhaustion (Payload Too Large)
    if file.size and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_PAYLOAD_TOO_LARGE,
            detail=f"File too large. Maximum allowed size is {MAX_FILE_SIZE // (1024 * 1024)}MB.",
        )

    temp_file = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    temp_file_path = temp_file.name

    try:
        # Securely copy stream and guarantee file handle closure
        try:
            shutil.copyfileobj(file.file, temp_file)
        finally:
            temp_file.close()

        logger.info(
            "Saved upload payload to system temp file: %s. Triggering ingestion...",
            temp_file_path,
        )
        ingestion = IngestionService()
        final_doc_id = ingestion.ingest_document(
            temp_file_path, original_filename=file.filename
        )

        return {
            "filename": file.filename,
            "status": "success",
            "document_id": final_doc_id,
            "message": "File uploaded, chunked, embedded, and stored successfully.",
        }
    except Exception as e:
        logger.exception("Ingestion failed for file %s", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )
    finally:
        # Clean up temporary files safely
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info("Cleaned up system temporary file: %s", temp_file_path)
            except Exception as ex:
                logger.warning(
                    "Could not delete system temporary file %s: %s",
                    temp_file_path,
                    ex,
                )


@router.get("/documents")
def list_documents():
    """
    Get a list of all ingested documents.
    """
    try:
        from app.repositories.local_repository import LocalRepository

        repository = LocalRepository()
        return repository.list_documents()
    except Exception as e:
        logger.exception("Failed to retrieve document list")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve document list: {str(e)}",
        )


# @router.delete("/documents/{document_id}")
# def delete_document(document_id: str):
#     """
#     Delete an ingested document and its index directory.
#     """
#     try:
#         from app.repositories.local_repository import LocalRepository
#         repository = LocalRepository()
#         repository.delete_document(document_id)
#         return {
#             "status": "success",
#             "message": f"Document '{document_id}' deleted successfully.",
#         }
#     except VectorStoreError as e:
#         if "not found" in str(e):
#             raise HTTPException(
#                 status_code=status.HTTP_404_NOT_FOUND,
#                 detail=str(e),
#             )
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=str(e),
#         )
#     except Exception as e:
#         logger.exception("Failed to delete document '%s'", document_id)
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Failed to delete document: {str(e)}",
#         )
