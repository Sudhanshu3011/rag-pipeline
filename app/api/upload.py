import os
import shutil
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.ingestion_service import IngestionService
from app.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...)
):
    """
    Upload a PDF document. Generates a unique document_id namespace and ingests the document.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Use system temporary file to ensure deployment readiness (e.g. serverless /tmp)
    # PyPDFLoader needs a file path on disk, so we write to a temporary file.
    temp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    temp_file_path = temp_file.name

    try:
        # Save upload payload stream directly to the temp file
        shutil.copyfileobj(file.file, temp_file)
        temp_file.close()  # Close the file handle so that loader can open it on Windows

        logger.info("Saved upload payload to system temp file: %s. Triggering ingestion...", temp_file_path)
        ingestion = IngestionService()
        final_doc_id = ingestion.ingest_document(
            temp_file_path,
            original_filename=file.filename
        )

        return {
            "filename": file.filename,
            "status": "success",
            "document_id": final_doc_id,
            "message": "File uploaded, chunked, embedded, and stored successfully."
        }
    except Exception as e:
        logger.exception("Ingestion failed for file %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # Ensure cleanup of the temporary file in all cases
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info("Cleaned up system temporary file: %s", temp_file_path)
            except Exception as ex:
                logger.warning("Could not delete system temporary file %s: %s", temp_file_path, ex)
