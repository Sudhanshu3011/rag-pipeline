from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split list of documents into structured text chunks and inject tracking metadata.
    """
    chunks = text_splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["chunk_id"] = str(uuid4())
        chunk.metadata["char_length"] = len(chunk.page_content)

    return chunks
