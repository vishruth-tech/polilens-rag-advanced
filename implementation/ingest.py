from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from multiprocessing import Pool
from tenacity import retry, wait_exponential
import os

load_dotenv(override=True)

# -----------------------------
# CONFIG
# -----------------------------
MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://api.groq.com/openai/v1"

DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge-base"
collection_name = "docs"
AVERAGE_CHUNK_SIZE = 100
WORKERS = 3

wait = wait_exponential(multiplier=1, min=10, max=240)

# Groq client for LLM calls
groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=BASE_URL
)

embedding_model = None


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embedding_model


# -----------------------------
# PYDANTIC MODELS
# -----------------------------
class Result(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words"
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk"
    )
    original_text: str = Field(
        description="The original text of this chunk, exactly as is"
    )

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )


class Chunks(BaseModel):
    chunks: list[Chunk]


# -----------------------------
# FETCH DOCUMENTS
# -----------------------------
def fetch_documents():
    documents = []
    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({
                    "type": doc_type,
                    "source": file.as_posix(),
                    "text": f.read()
                })
    print(f"Loaded {len(documents)} documents")
    return documents


# -----------------------------
# PROMPT
# -----------------------------
def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and split it into overlapping chunks for a Knowledge Base.

The document is from the shared drive of a company called PoliLens.
The document type is: {document["type"]}
Retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
Divide the document as you see fit — the entire document must be covered.
This document should be split into at least {how_many} chunks.
Include about 25% overlap between chunks (roughly 50 words).

For each chunk provide:
- headline: a brief heading most likely to be surfaced in a query
- summary: a few sentences summarizing the chunk
- original_text: the original text exactly as is

Return ALL chunks covering the entire document.

Here is the document:

{document["text"]}

Respond with the chunks in JSON format.
"""


# -----------------------------
# PROCESS DOCUMENT
# -----------------------------
@retry(wait=wait)
def process_document(document):
    messages = [{"role": "user", "content": make_prompt(document)}]

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={"type": "json_object"}
    )

    reply = response.choices[0].message.content

    # Parse JSON manually since Groq doesn't support Pydantic directly
    import json
    data = json.loads(reply)

    # Handle both {"chunks": [...]} and direct list
    if isinstance(data, dict) and "chunks" in data:
        raw_chunks = data["chunks"]
    elif isinstance(data, list):
        raw_chunks = data
    else:
        raw_chunks = []

    results = []
    for c in raw_chunks:
        chunk = Chunk(
            headline=c.get("headline", ""),
            summary=c.get("summary", ""),
            original_text=c.get("original_text", "")
        )
        results.append(chunk.as_result(document))

    return results


# -----------------------------
# CREATE CHUNKS
# -----------------------------
def create_chunks(documents):
    chunks = []
    with Pool(processes=WORKERS) as pool:
        for result in tqdm(
            pool.imap_unordered(process_document, documents),
            total=len(documents)
        ):
            chunks.extend(result)
    return chunks


# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------
def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)

    # Delete existing collection if exists
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)

    texts = [chunk.page_content for chunk in chunks]

    print(f"Embedding {len(texts)} chunks with HuggingFace...")
    model = get_embedding_model()
    vectors = model.encode(texts, show_progress_bar=True).tolist()

    collection = chroma.get_or_create_collection(collection_name)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metas
    )

    print(f"Vector store created with {collection.count()} documents")


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Ingestion complete")