from uuid import uuid4

from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""]
)


def chunk_documents(documents: list[Document]) -> list[Document]:

    chunks = text_splitter.split_documents(documents)

    for chunk in chunks:

        chunk.metadata["chunk_id"] = str(uuid4())

    return chunks
