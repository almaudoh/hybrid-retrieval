# LangChain RAG - Python Implementation

This is a Python implementation of a Retrieval-Augmented Generation (RAG) system using LangChain, supporting hybrid retrieval with both vector search and BM25 keyword search.

## Features

- **Document Loading**: Support for .txt, .pdf, .csv, .docx, and .pptx files
- **Text Splitting**: Configurable recursive character text splitting with chunk size and overlap
- **Vector Stores**: Support for Chroma, FAISS, and Pinecone
- **Embeddings**: HuggingFace embeddings (default) or OpenAI embeddings
- **Hybrid Retrieval**: Combines BM25 keyword search with vector similarity search
- **LLM Integration**: ChatOpenAI integration for generating answers
- **LCEL Chains**: LangChain Expression Language (LCEL) for composing chains

## Installation

1. **Clone and navigate to the directory**:
   ```bash
   cd hybrid-retrieval
   ```

2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

## Usage

### Basic Usage

```python
from rag import RAGDocumentUploader

# Initialize uploader
uploader = RAGDocumentUploader(
    embeddings=None,   # defaults to HuggingFace
    vector_store_type="chroma",
    chunk_size=500,
    chunk_overlap=50,
)

# Upload and index a document
uploader.upload_and_index("path/to/document.txt")

# Create retriever
retriever = uploader.get_retriever("hybrid", weights=(0.5, 0.5))

# Query
docs = retriever.get_relevant_documents("your query")
```

### Running the Example

```bash
python rag.py
```

## Key Differences from TypeScript Version

### Imports
- Python uses `langchain_*` packages and community integrations
- TypeScript uses `@langchain/*` packages

### Sync vs Async
- Python methods are synchronous
- TypeScript methods are async and require `await`

### File Operations
- Python uses `pathlib.Path`
- TypeScript uses `fs` and `path`

### Vector Stores
- **FAISS**: Native in Python
- **Chroma**: Similar API in both
- **Pinecone**: Uses `langchain_pinecone` and `pinecone` client

### Retriever Types
- Hybrid uses `EnsembleRetriever` with weighted BM25 + vector retriever
- Vector and BM25 retrievers work out of the box

## Configuration

### Vector Store Types
- `"chroma"` (default): Local persistent vector database
- `"faiss"`: In-memory FAISS vector store
- `"pinecone"`: Cloud-hosted vector database

### Chunk Configuration
```python
RAGDocumentUploader(
    embeddings=embeddings,
    vector_store_type=vector_store_type,
    chunk_size=500,      # default: 500
    chunk_overlap=50     # default: 50
)
```

## API Reference

### RAGDocumentUploader

#### Methods

- **`load_document(file_path: str) -> List[Document]`**
  - Loads and splits a document from file
  - Supports: .txt, .pdf, .csv, .docx, .pptx

- **`add_documents(documents: List[Document]) -> None`**
  - Adds documents to the indexing system

- **`build_vector_store() -> None`**
  - Builds the vector store with indexed documents

- **`build_bm25_retriever() -> None`**
  - Builds the BM25 retriever

- **`upload_and_index(file_path: str) -> List[Document]`**
  - Single-document upload and immediate indexing

- **`upload_batch(file_paths: List[str]) -> int`**
  - Batch upload multiple documents

- **`get_retriever(retriever_type: str = "hybrid", weights: tuple = (0.5, 0.5))`**
  - Returns a retriever instance
  - Types: "hybrid", "vector", "bm25"

- **`get_document_summary() -> Dict[str, Any]`**
  - Returns metadata about indexed documents

## Environment Variables

```env
# Required for OpenAI embeddings or ChatOpenAI
OPENAI_API_KEY=sk-...

# Optional (for Pinecone)
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=...
```

## Dependencies

### Core
- `langchain-core`
- `langchain-community`
- `langchain-openai`
- `langchain-huggingface`
- `langchain-text-splitters`

### Vector Stores
- `chromadb`
- `faiss-cpu`
- `langchain-pinecone`
- `pinecone`

### Utilities
- `python-dotenv`

## Notes

- Default embeddings use `all-MiniLM-L6-v2` via HuggingFace for local inference.
- The example in [rag.py](rag.py) creates a sample text file if `data/sample_docs.txt` does not exist.
- For Pinecone, ensure your index is created and `PINECONE_INDEX_NAME` is set.

## License

MIT
