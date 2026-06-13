from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import os
from typing import List, Dict, Any
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate, format_document
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from app.services.retrieval_service import RetrievalService
from app.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

# Load the retrieval service lazily on the first request to ensure
# that startup finishes instantly and doesn't block if there is a delay
# in loading large models or configurations.
retrieval_service = None


def get_retrieval_service() -> RetrievalService:
    global retrieval_service
    if retrieval_service is None:
        logger.info("Initializing RetrievalService for Chat API...")
        retrieval_service = RetrievalService()
    return retrieval_service


# Request & Response Schemas
class ChatRequest(BaseModel):
    query: str
    document_id: str
    mode: str = "hybrid"


class DocumentResponse(BaseModel):
    page_content: str
    metadata: Dict[str, Any]


class CitationInfo(BaseModel):
    number: int
    source: str
    page: int | None = None
    chunk_id: str | None = None


class ChatResponse(BaseModel):
    query: str
    document_id: str
    mode: str
    answer: str
    documents: List[DocumentResponse]
    citations: List[CitationInfo]



# Lazy load the LLM instance to keep startup fast
llm = None


def get_llm() -> ChatGroq:
    global llm
    if llm is None:
        from app.config import settings
        from langchain_groq import ChatGroq

        logger.info("Initializing ChatGroq with model '%s'...", settings.GROQ_LLM_MODEL)
        llm = ChatGroq(
            model=settings.GROQ_LLM_MODEL,
            groq_api_key=settings.GROQ_API_KEY,
            temperature=0.0,
        )
    return llm


# Define the LangChain RAG pipeline Runnable.
# Wrapping the retrieval and generation logic inside a RunnableLambda ensures
# that the parent run logs and all sub-run logs (Retrieval and LLM calls) are
# automatically formatted and tracked inside LangSmith.
def run_rag_pipeline(input_data):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    query = input_data["query"]
    document_id = input_data["document_id"]
    mode = input_data.get("mode", "hybrid")

    # 1. Retrieve the relevant context segments
    docs = get_retrieval_service().retrieve(
        query=query, document_id=document_id, mode=mode
    )

    # 2. Construct context block and build citation references
    document_prompt = PromptTemplate.from_template(
        "[{source_number}]\nSource: {file_name}\nPage: {page}\n\n{page_content}"
    )

    context_parts = []
    citations_list = []
    
    for i, doc in enumerate(docs, start=1):
        source_name = doc.metadata.get("file_name") or doc.metadata.get("source") or "Unknown Source"
        source_basename = os.path.basename(source_name)
        page = doc.metadata.get("page")
        page_val = int(page) + 1 if page is not None else None
        chunk_id = doc.metadata.get("chunk_id")
        
        citations_list.append({
            "number": i,
            "source": source_basename,
            "page": page_val,
            "chunk_id": chunk_id
        })
        
        temp_doc = Document(
            page_content=doc.page_content,
            metadata={
                **doc.metadata,
                "source_number": i,
                "file_name": source_basename,
                "page": page_val if page_val is not None else "N/A"
            }
        )
        context_parts.append(format_document(temp_doc, document_prompt))
    
    context = "\n\n".join(context_parts)

    # 3. Format prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer the user's query using only the provided context. "
                "Cite the sources you use in your answer inline by placing the source number in brackets, e.g., [1] or [2]. "
                'If the answer is not in the context, say "I don\'t know.". Do not make up facts.',
            ),
            ("user", "Context:\n{context}\n\nQuery: {query}"),
        ]
    )

    # 4. Invoke LLM and extract string output
    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "query": query})

    return {"answer": answer, "documents": docs, "citations": citations_list}


rag_runnable = RunnableLambda(run_rag_pipeline)


@router.post("/chat", response_model=ChatResponse)
async def chat_retrieve(request: ChatRequest):
    """
    Retrieve documents relevant to the query and generate an answer using Groq LLM.
    Executes via a LangChain Runnable to support LangSmith tracing.
    """
    try:
        logger.info(
            "Received chat request for query: '%s', document_id: '%s', mode: '%s'",
            request.query,
            request.document_id,
            request.mode,
        )

        # Invoke the Runnable. This will create a trace in LangSmith automatically.
        result = rag_runnable.invoke(
            {
                "query": request.query,
                "document_id": request.document_id,
                "mode": request.mode,
            }
        )

        response_docs = [
            DocumentResponse(page_content=doc.page_content, metadata=doc.metadata)
            for doc in result["documents"]
        ]

        return ChatResponse(
            query=request.query,
            document_id=request.document_id,
            mode=request.mode,
            answer=result["answer"],
            documents=response_docs,
            citations=result["citations"],
        )
    except Exception as e:
        logger.exception("Chat retrieval/generation Runnable failed")
        raise HTTPException(status_code=500, detail=f"Chat execution failed: {str(e)}")
