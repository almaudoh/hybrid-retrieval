# LangChain RAG - TypeScript Implementation

This is a TypeScript implementation of a Retrieval-Augmented Generation (RAG) system using LangChain v1, supporting hybrid retrieval with both vector search and BM25 keyword search.

## Features

- **Document Loading**: Support for .txt, .pdf, .csv, and .docx files
- **Text Splitting**: Configurable recursive character text splitting with chunk size and overlap
- **Vector Stores**: Support for Chroma, FAISS (via HNSWLib), and Pinecone
- **Embeddings**: HuggingFace embeddings (default) or OpenAI embeddings
- **Hybrid Retrieval**: Combines BM25 keyword search with vector similarity search
- **LLM Integration**: ChatOpenAI integration for generating answers
- **LCEL Chains**: Modern LangChain Expression Language (LCEL) for composing chains

## Installation

1. **Clone and navigate to the directory**:
   ```bash
   cd hybrid-retrieval
   ```

2. **Install dependencies**:
   ```bash
   npm install
   ```

3. **Set up environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

## Usage

### Basic Usage

```typescript
import { RAGDocumentUploader } from "./rag";

// Initialize uploader
const uploader = new RAGDocumentUploader(
  undefined,     // embeddings (uses HuggingFace by default)
  "chroma",      // vector store type
  500,           // chunk size
  50             // chunk overlap
);

// Upload and index a document
await uploader.uploadAndIndex("path/to/document.txt");

// Create retriever
const retriever = uploader.getRetriever("hybrid", [0.5, 0.5]);

// Query
const answer = await retriever.getRelevantDocuments(query);
```

### Running the Example

```bash
# Development with tsx
npm run dev

# Build for production
npm run build

# Run compiled code
npm start
```

## Key Differences from Python Version

### Import Statements
- Python uses `from langchain_*` imports → TypeScript uses `@langchain/*` packages

### Async/Await
- Python methods are synchronous → TypeScript methods are async and require `await`
- Example: `await uploader.loadDocument(filePath)`

### File Operations
- Python's `Path` → TypeScript's `fs` and `path` modules
- Example: `fs.existsSync()` instead of `Path.exists()`

### Error Handling
- Custom `FileNotFoundError` class defined for Python compatibility
- TypeScript requires explicit error types

### Vector Stores
- **FAISS**: Python's `FAISS` → TypeScript's `HNSWLib` (CPU-based alternative)
- **Chroma**: Similar API but async methods
- **Pinecone**: Uses `@langchain/pinecone` package

### Embeddings
- Default: `HuggingFaceEmbeddings` with Xenova model
- Can use OpenAI embeddings by passing to constructor

### Retriever Types
- Hybrid retriever implementation simplified (refer to hybrid implementation notes)
- Vector and BM25 retrievers work out of the box

## Configuration

### Vector Store Types
- `"chroma"` (default): Local persistent vector database
- `"faiss"`: FAISS via HNSWLib JavaScript binding
- `"pinecone"`: Cloud-hosted vector database

### Chunk Configuration
```typescript
new RAGDocumentUploader(
  embeddings,
  vectorStoreType,
  chunkSize,      // default: 500
  chunkOverlap    // default: 50
);
```

## API Reference

### RAGDocumentUploader

#### Methods

- **`loadDocument(filePath: string): Promise<Document[]>`**
  - Loads and splits a document from file
  - Supports: .txt, .pdf, .csv, .docx

- **`addDocuments(documents: Document[]): void`**
  - Adds documents to the indexing system

- **`buildVectorStore(): Promise<void>`**
  - Builds the vector store with indexed documents

- **`buildBM25Retriever(): Promise<void>`**
  - Builds the BM25 retriever

- **`uploadAndIndex(filePath: string): Promise<Document[]>`**
  - Single-document upload and immediate indexing

- **`uploadBatch(filePaths: string[]): Promise<number>`**
  - Batch upload multiple documents

- **`getRetriever(retrieverType?: string, weights?: [number, number])`**
  - Returns a retriever instance
  - Types: "hybrid", "vector", "bm25"

- **`getDocumentSummary(): DocumentSummary`**
  - Returns metadata about indexed documents

## Environment Variables

```env
# Required
OPENAI_API_KEY=sk-...

# Optional (for Pinecone)
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=...
```

## Dependencies

### Core
- `@langchain/core`: Core LangChain interfaces
- `@langchain/openai`: OpenAI integration
- `@langchain/community`: Community integrations
- `langchain`: Main package

### Vector Stores
- `@langchain/community`: Chroma and HNSWLib
- `@langchain/pinecone`: Pinecone integration (optional)

### Development
- `typescript`: TypeScript compiler
- `tsx`: TypeScript executor for Node.js
- `@types/node`: Node.js type definitions

## Notes

- The hybrid retriever in this implementation uses vector retrieval by default. For true hybrid search with ensemble weighting, consider using a custom implementation that combines both retrievers.
- HuggingFace embeddings use the `Xenova/all-MiniLM-L6-v2` model, which runs locally without API keys.
- Vector store persists data locally for Chroma and HNSWLib (useful for development).

## License

MIT
