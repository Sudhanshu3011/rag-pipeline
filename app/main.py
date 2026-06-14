from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.health import router as health_router
from app.api.upload import router as upload_router
from app.api.chat import router as chat_router
from app.core.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="RAG Pipeline API",
    description="FastAPI service for RAG document uploads and retrieval with LangSmith Runnable tracing.",
    version="0.1.0",
)

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Routers
app.include_router(health_router, prefix="/api", tags=["Health"])
app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])


@app.get("/")
async def root():
    return {
        "message": "Welcome to the RAG Pipeline API. Swagger UI available at /docs, ReDoc at /redoc."
    }


logger.info("FastAPI service startup configuration complete.")
