from langchain_core.documents import Document
import re


def preprocess_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Clean the page content of all documents.
    """

    cleaned_documents = []

    for doc in documents:

        text = doc.page_content

        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\.{2,}", ".", text)
        text = text.strip()

        cleaned_documents.append(Document(page_content=text, metadata=doc.metadata))

    return cleaned_documents
