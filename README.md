# Hybrid RAG Pipeline with Pinecone Hosted Inference & Groq

A high-performance, production-ready Hybrid RAG (Retrieval-Augmented Generation) pipeline API. The system uses a decoupled architecture to load documents, preprocess/chunk them, generate dense embeddings locally, generate sparse embeddings via Pinecone's hosted inference API, store them in a partitioned namespace, and perform hybrid search with Groq LLM-driven answers and structured citation tracking.

---

## 🏗️ Architecture & Process Flow

The pipeline is split into two primary workflows: **Ingestion** (Write path) and **Retrieval & Generation** (Read path).

```mermaid
flowchart TD
    subgraph Ingestion [Ingestion Flow]
        A[Upload PDF/TXT/DOCX] --> B[load_document]
        B --> C[preprocess_documents]
        C --> D[chunk_documents]
        D --> E[EmbeddingService - local dense]
        D --> F[SparseEmbeddingService - Pinecone API]
        E --> G[Combine & Upsert Vectors]
        F --> G
        G --> H[(Pinecone Index Namespace)]
    end

    subgraph SearchGen [Retrieval & Generation Flow]
        I[User Query] --> J[EmbeddingService - dense]
        I --> K[SparseEmbeddingService - sparse]
        J --> L[Hybrid Scale & Query]
        K --> L
        L --> M[(Pinecone Index Namespace)]
        M --> N[Retrieve Top K Chunks]
        N --> O[Format with Document Prompt]
        O --> P[Groq Chat Completion]
        P --> Q[JSON Response: Answer & Citations]
    end
```

---

## 🛠️ Key Components & Services

### 1. Ingestion Service ([ingestion_service.py](file:///c:/Users/kumar/OneDrive/Desktop/My_projects/rag-pipeline/app/services/ingestion_service.py))
Responsible for processing raw document files and indexing them.
*   **Loading & Processing**: Documents are read via LangChain loaders (`PyPDFLoader`, `Docx2txtLoader`, `TextLoader`), sanitized, and split using `RecursiveCharacterTextSplitter`.
*   **Dense Embeddings**: Generated locally using a SentenceTransformers model (`sentence-transformers/all-MiniLM-L6-v2`) to capture deep semantic meanings.
*   **Sparse Embeddings**: Offloaded to **Pinecone's Hosted Inference API** utilizing the `pinecone-sparse-english-v0` model. This yields highly precise token-importance scores for lexical matching without requiring local statistical fitting or dumping configuration state files to disk.
*   **Vector Storage**: Uploads dense-sparse vectors to Pinecone under a unique `document_id` namespace, keeping document scopes isolated.

### 2. Retrieval Service ([retrieval_service.py](file:///c:/Users/kumar/OneDrive/Desktop/My_projects/rag-pipeline/app/services/retrieval_service.py))
Queries Pinecone indexes using one of three modes:
*   **Dense Mode**: Core semantic search using local dense query embeddings.
*   **Sparse Mode**: Lexical keyword matching using Pinecone inference sparse query vectors.
*   **Hybrid Mode**: Convex scaling combining both dense and sparse vectors utilizing a configurable `dense_weight` ($\alpha$) parameter:
    $$\text{Score} = \alpha \cdot \text{DenseScore} + (1 - \alpha) \cdot \text{SparseScore}$$

### 3. Generation & Citation System ([chat.py](file:///c:/Users/kumar/OneDrive/Desktop/My_projects/rag-pipeline/app/api/chat.py))
*   **Prompt Formatting**: Context documents are structured using LangChain's `PromptTemplate` and `format_document` in the following strict format:
    ```markdown
    [{source_number}]
    Source: {file_name}
    Page: {page}

    {page_content}
    ```
*   **LLM Synthesis**: The formatted context is sent to Groq's LLM (`meta-llama/llama-4-scout-17b-16e-instruct`), which is prompted to output inline citations (e.g. `[1]`) referencing specific sources.
*   **Citations Payload**: Returns the answer alongside a clean, structured list of citations mapping index numbers back to filenames, page numbers, and vector database chunk IDs.

---

## 🚀 Getting Started

### 📋 Prerequisites
*   Python 3.12+
*   Pinecone API Key & Index
*   Groq API Key

### ⚙️ Environment Configuration
Create a `.env` file in the root of the project:

```ini
PINECONE_API_KEY="your-pinecone-api-key"
PINECONE_INDEX_NAME="your-index-name"
GROQ_API_KEY="your-groq-api-key"
GROQ_LLM_MODEL="meta-llama/llama-4-scout-17b-16e-instruct"
```

### 📦 Setup & Run

1.  **Initialize Virtual Environment & Install Dependencies**:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt   # or use pyproject.toml / uv lock
    ```
2.  **Start the Server**:
    ```bash
    .venv\Scripts\python -m uvicorn app.main:app --reload
    ```
    The API documentation will be available at `http://127.0.0.1:8000/docs`.

---

## 🔌 API Endpoints

### `POST /api/upload`
Uploads a document (PDF), splits it into chunks, and stores its dense and sparse representations in a unique Pinecone namespace.
*   **Response**:
    ```json
    {
      "filename": "annual_report.pdf",
      "status": "success",
      "document_id": "doc_a8f27e_annual_report",
      "message": "File uploaded, chunked, embedded, and stored successfully."
    }
    ```

### `POST /api/chat`
Retrieves matching documents and generates a response based on the query.
*   **Request**:
    ```json
    {
      "query": "What is the net profit growth?",
      "document_id": "doc_a8f27e_annual_report",
      "mode": "hybrid"
    }
    ```
*   **Response**:
    ```json
    {
      "query": "What is the net profit growth?",
      "document_id": "doc_a8f27e_annual_report",
      "mode": "hybrid",
      "answer": "The net profit grew by 15% year-over-year [1].",
      "documents": [...],
      "citations": [
        {
          "number": 1,
          "source": "annual_report.pdf",
          "page": 4,
          "chunk_id": "6c8e31-8f2b..."
        }
      ]
    }
    ```

### `GET /api/health`
Checks Pinecone index connectivity and displays active namespaces (uploaded document IDs).
