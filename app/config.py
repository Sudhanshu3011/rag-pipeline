import os
from dotenv import load_dotenv

load_dotenv(override=True)


class Settings:
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "")
    GROQ_LLM_MODEL: str = os.getenv(
        "GROQ_LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
    )
    LANGCHAIN_TRACING_V2: str = os.getenv("LANGCHAIN_TRACING_V2", "false")
    LANGCHAIN_API_KEY: str = os.getenv("LANGCHAIN_API_KEY", "")
    LANGCHAIN_PROJECT: str = os.getenv("LANGCHAIN_PROJECT", "rag-pipeline")


settings = Settings()
