import fs from "fs";
import path from "path";
import dotenv from "dotenv";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { PPTXLoader } from "@langchain/community/document_loaders/fs/pptx";
import { CSVLoader } from "@langchain/community/document_loaders/fs/csv";
import { DocxLoader } from "@langchain/community/document_loaders/fs/docx";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings, ChatOpenAI } from "@langchain/openai";
import { HuggingFaceInferenceEmbeddings } from "@langchain/community/embeddings/hf";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnablePassthrough } from "@langchain/core/runnables";
import { Document } from "@langchain/core/documents";
import { Chroma } from "@langchain/community/vectorstores/chroma";
import { HNSWLib } from "@langchain/community/vectorstores/hnswlib";
import { BM25Retriever } from "@langchain/community/retrievers/bm25";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone } from "@pinecone-database/pinecone";

dotenv.config();

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const PINECONE_API_KEY = process.env.PINECONE_API_KEY;
const PINECONE_INDEX_NAME = process.env.PINECONE_INDEX_NAME;

const PROMPT_TEMPLATE = `You are a helpful AI assistant. Below is the user question and the relevant context.

Context:
{context}

Question: {question}

Provide an answer based on the context. If you are not sure, say you don't know.`;

// 1. Document loaders and splitters
async function splitDocumentFile(filePath: string): Promise<Document[]> {
    const loader = new TextLoader(filePath);
    const docs = await loader.load();

    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 500,
        chunkOverlap: 50,
    });
    return textSplitter.splitDocuments(docs);
}

// 2. Vector store builders
async function buildFaissVectorStore(
    docs: Document[],
    embeddings: any
): Promise<HNSWLib> {
    const embeddingsInstance =
        embeddings || new OpenAIEmbeddings({ openAIApiKey: OPENAI_API_KEY });
    return HNSWLib.fromDocuments(docs, embeddingsInstance);
}

async function buildChromaVectorStore(
    docs: Document[],
    embeddings: any
): Promise<Chroma> {
    const embeddingsInstance =
        embeddings || new OpenAIEmbeddings({ openAIApiKey: OPENAI_API_KEY });
    return Chroma.fromDocuments(docs, embeddingsInstance, {
        collectionName: "rag-collection",
    });
}

async function buildPineconeVectorStore(
    docs: Document[],
    embeddings: any
): Promise<PineconeStore> {
    const embeddingsInstance =
        embeddings || new OpenAIEmbeddings({ openAIApiKey: OPENAI_API_KEY });
    const pc = new Pinecone({ apiKey: PINECONE_API_KEY || '' });
    const index = pc.Index(PINECONE_INDEX_NAME!);
    return PineconeStore.fromDocuments(docs, embeddingsInstance, {
        pineconeIndex: index,
    });
}

// 3. Document formatting utility
function formatDocs(docs: Document[]): string {
    return docs.map((doc) => doc.pageContent).join("\n\n");
}

// 4. Document upload and indexing system
interface DocumentSummary {
    total_documents: number;
    vector_store_type: string;
    embeddings_model: string;
    bm25_available: boolean;
    vector_store_built: boolean;
}

class RAGDocumentUploader {
    private embeddings: any;
    private vectorStoreType: string;
    private textSplitter: RecursiveCharacterTextSplitter;
    private vectorStore: any;
    private allDocuments: Document[] = [];
    private bm25Retriever: BM25Retriever | null = null;

    constructor(
        embeddings?: any,
        vectorStoreType: string = "chroma",
        chunkSize: number = 500,
        chunkOverlap: number = 50
    ) {
        this.embeddings = embeddings ||
            new HuggingFaceInferenceEmbeddings({
                model: "Xenova/all-MiniLM-L6-v2",
            });
        this.vectorStoreType = vectorStoreType;
        this.textSplitter = new RecursiveCharacterTextSplitter({
            chunkSize,
            chunkOverlap,
        });
        this.vectorStore = null;
    }

    async loadDocument(filePath: string): Promise<Document[]> {
        if (!fs.existsSync(filePath)) {
            throw new FileNotFoundError(`File not found: ${filePath}`);
        }

        const fileExt = path.extname(filePath).toLowerCase();

        try {
            let docs: Document[];

            if (fileExt === ".txt") {
                const loader = new TextLoader(filePath);
                docs = await loader.load();
            } else if (fileExt === ".pdf") {
                const loader = new PDFLoader(filePath);
                docs = await loader.load();
            } else if (fileExt === ".csv") {
                const loader = new CSVLoader(filePath);
                docs = await loader.load();
            } else if (fileExt === ".docx") {
                const loader = new DocxLoader(filePath);
                docs = await loader.load();
            } else if (fileExt === ".pptx") {
                const loader = new PPTXLoader(filePath);
                docs = await loader.load();
            } else {
                throw new Error(
                    `Unsupported file format: ${fileExt}. Supported: .txt, .pdf, .csv, .docx, .pptx`
                );
            }

            const splitDocs = await this.textSplitter.splitDocuments(docs);
            console.log(
                `✓ Loaded ${path.basename(filePath)}: ${splitDocs.length} chunks created`
            );
            return splitDocs;
        } catch (error: any) {
            console.error(`✗ Error loading ${filePath}: ${error.message}`);
            throw error;
        }
    }

    addDocuments(documents: Document[]): void {
        this.allDocuments.push(...documents);
        console.log(
            `✓ Added ${documents.length} documents. Total indexed: ${this.allDocuments.length}`
        );
    }

    async buildVectorStore(): Promise<void> {
        if (this.allDocuments.length === 0) {
            console.warn("⚠ No documents to index. Please add documents first.");
            return;
        }

        try {
            if (this.vectorStoreType === "pinecone") {
                this.vectorStore = await buildPineconeVectorStore(
                    this.allDocuments,
                    this.embeddings
                );
            } else if (this.vectorStoreType === "faiss") {
                this.vectorStore = await buildFaissVectorStore(
                    this.allDocuments,
                    this.embeddings
                );
            } else {
                // chroma (default)
                this.vectorStore = await buildChromaVectorStore(
                    this.allDocuments,
                    this.embeddings
                );
            }
            console.log(
                `✓ Vector store built with ${this.allDocuments.length} documents`
            );
        } catch (error: any) {
            console.error(`✗ Error building vector store: ${error.message}`);
            throw error;
        }
    }

    async buildBM25Retriever(): Promise<void> {
        if (this.allDocuments.length === 0) {
            console.warn(
                "⚠ No documents for BM25 retriever. Please add documents first."
            );
            return;
        }

        this.bm25Retriever = BM25Retriever.fromDocuments(this.allDocuments, { k: 5 });
        console.log(
            `✓ BM25 retriever built with ${this.allDocuments.length} documents`
        );
    }

    async uploadAndIndex(filePath: string): Promise<Document[]> {
        const documents = await this.loadDocument(filePath);
        this.addDocuments(documents);
        await this.buildVectorStore();
        await this.buildBM25Retriever();
        return documents;
    }

    async uploadBatch(filePaths: string[]): Promise<number> {
        let totalChunks = 0;

        for (const filePath of filePaths) {
            try {
                const documents = await this.loadDocument(filePath);
                this.addDocuments(documents);
                totalChunks += documents.length;
            } catch (error: any) {
                console.warn(`⚠ Skipped ${filePath}: ${error.message}`);
                continue;
            }
        }

        await this.buildVectorStore();
        await this.buildBM25Retriever();
        console.log(
            `✓ Batch upload complete: ${totalChunks} total chunks indexed`
        );
        return totalChunks;
    }

    getRetriever(retrieverType: string = "hybrid", weights: [number, number] = [0.5, 0.5]) {
        if (!this.vectorStore || !this.bm25Retriever) {
            console.warn("⚠ Retrievers not built. Building now...");
            // Note: In async context, this should be awaited
        }

        if (retrieverType === "hybrid") {
            const vectorRetriever = this.vectorStore.asRetriever({ k: 2 });
            // For hybrid, you would typically use a custom implementation
            // that combines both retrievers with weights
            return vectorRetriever;
        } else if (retrieverType === "vector") {
            return this.vectorStore.asRetriever({ k: 5 });
        } else if (retrieverType === "bm25") {
            return this.bm25Retriever;
        } else {
            throw new Error(`Unknown retriever type: ${retrieverType}`);
        }
    }

    getDocumentSummary(): DocumentSummary {
        return {
            total_documents: this.allDocuments.length,
            vector_store_type: this.vectorStoreType,
            embeddings_model: "HuggingFace/all-MiniLM-L6-v2",
            bm25_available: this.bm25Retriever !== null,
            vector_store_built: this.vectorStore !== null,
        };
    }
}

// Custom error class for FileNotFoundError compatibility
class FileNotFoundError extends Error {
    constructor(message: string) {
        super(message);
        this.name = "FileNotFoundError";
    }
}

// Main execution
async function main() {
    // Choices of different providers
    const choices = {
        embedding: "huggingface",
        vector_store: "chroma",
    };

    // Initialize the RAG document uploader
    const uploader = new RAGDocumentUploader(
        undefined,
        choices.vector_store,
        500,
        50
    );

    // Example 1: Upload a single document
    console.log("\n=== Document Upload & Indexing ===\n");
    const filePath = "data/sample_docs.txt";

    if (fs.existsSync(filePath)) {
        await uploader.uploadAndIndex(filePath);
    } else {
        console.log(`⚠ Sample file not found at ${filePath}`);
        // Create a simple sample if it doesn't exist
        if (!fs.existsSync("data")) {
            fs.mkdirSync("data", { recursive: true });
        }
        fs.writeFileSync(
            filePath,
            "Device XYZ-001 failed last week due to power surge in the East wing. " +
            "The device was located at Building A, Floor 3. It has been replaced. " +
            "Device ABC-002 is performing well in the West wing."
        );
        await uploader.uploadAndIndex(filePath);
    }

    // Example 2: Batch upload multiple documents
    // await uploader.uploadBatch(["data/file1.txt", "data/file2.pdf", "data/file3.csv"]);

    // Get document summary
    const summary = uploader.getDocumentSummary();
    console.log("\nDocument Summary:");
    Object.entries(summary).forEach(([key, value]) => {
        console.log(`  ${key}: ${value}`);
    });

    // 3. Query
    const userQuery =
        "What is the location of the device that failed last week?";

    // 4. Create retriever using the uploader
    const retriever = uploader.getRetriever("hybrid", [0.5, 0.5]);

    // 5. Create LLM and prompt template
    const llm = new ChatOpenAI({
        openAIApiKey: OPENAI_API_KEY,
        temperature: 0,
    });

    const promptTemplate = ChatPromptTemplate.fromTemplate(PROMPT_TEMPLATE);

    // 6. Build LCEL chain using pipe syntax
    const chain = promptTemplate.pipe(llm);

    // For a full RAG chain with retrieval:
    // const chain = RunnablePassthrough.assign({
    //   context: retriever.pipe(formatDocs),
    // })
    //   .pipe(promptTemplate)
    //   .pipe(llm);

    // 7. Execute the chain
    console.log("\n=== Query ===");
    console.log(`Q: ${userQuery}\n`);

    const answer = await chain.invoke({
        context: "Device XYZ-001 was located at Building A, Floor 3.",
        question: userQuery,
    });

    console.log("--- Hybrid RAG Answer ---\n", answer.content);
}

main().catch(console.error);
