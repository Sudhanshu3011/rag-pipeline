import re
import unicodedata
from langchain_core.documents import Document


def preprocess_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Clean the page content of all documents in a robust, structure-preserving manner.
    """

    cleaned_documents = []

    for doc in documents:
        text = doc.page_content

        # Normalize Unicode characters (standardizing ligatures, compatibility characters)
        text = unicodedata.normalize("NFKC", text)

        # Remove non-printable control characters, keeping newlines, carriage returns, and tabs
        text = "".join(
            ch
            for ch in text
            if ch == "\n"
            or ch == "\r"
            or ch == "\t"
            or unicodedata.category(ch)[0] != "C"
        )

        # Collapse duplicate dots
        text = re.sub(r"\.{2,}", ".", text)

        # Collapse horizontal whitespaces (spaces and tabs) to a single space
        text = re.sub(r"[ \t]+", " ", text)

        # Collapse consecutive newlines (more than 2) to exactly 2 newlines (paragraph separator)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip horizontal whitespace from the start/end of each individual line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines).strip()

        cleaned_documents.append(Document(page_content=text, metadata=doc.metadata))

    return cleaned_documents
