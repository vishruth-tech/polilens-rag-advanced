from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from tenacity import retry, wait_exponential
from pathlib import Path
import os
import json

load_dotenv(override=True)

# -----------------------------
# CONFIG
# -----------------------------
MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://api.groq.com/openai/v1"

DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
collection_name = "docs"

RETRIEVAL_K = 20
FINAL_K = 10

wait = wait_exponential(multiplier=1, min=10, max=240)

# Groq client
groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=BASE_URL
)

# HuggingFace embedding model (same as ingest.py — must match)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ChromaDB
chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

# -----------------------------
# SYSTEM PROMPT
# -----------------------------
SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing PoliLens — an AI-powered insurance company.
You are chatting with a user about PoliLens.
Your answer will be evaluated for accuracy, relevance and completeness.
If you don't know the answer, say so.

For context, here are specific extracts from the Knowledge Base that might be relevant:
{context}

With this context, please answer the user's question accurately and completely.
"""


# -----------------------------
# PYDANTIC MODELS
# -----------------------------
class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="Chunk IDs ordered from most relevant to least relevant"
    )


# -----------------------------
# QUERY REWRITING
# -----------------------------
@retry(wait=wait)
def rewrite_query(question, history=[]):
    message = f"""
You are helping search a Knowledge Base about PoliLens insurance company.

Conversation history:
{history}

User's current question:
{question}

Rewrite this as a short, specific search query most likely to find relevant content.
IMPORTANT: Respond ONLY with the search query, nothing else.
"""
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": message}]
    )
    return response.choices[0].message.content.strip()


# -----------------------------
# RETRIEVAL
# -----------------------------
def fetch_context_unranked(question):
    vector = embedding_model.encode([question]).tolist()[0]
    results = collection.query(query_embeddings=[vector], n_results=RETRIEVAL_K)
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=doc, metadata=meta))
    return chunks


def merge_chunks(chunks1, chunks2):
    merged = chunks1[:]
    existing = {chunk.page_content for chunk in chunks1}
    for chunk in chunks2:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


# -----------------------------
# RERANKING
# -----------------------------
@retry(wait=wait)
def rerank(question, chunks):
    user_prompt = f"Question: {question}\n\nRank these chunks by relevance (most relevant first). Return only the list of chunk IDs.\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n{chunk.page_content}\n\n"

    messages = [
        {
            "role": "system",
            "content": "You are a document re-ranker. Return a JSON object with an 'order' field containing chunk IDs ranked from most to least relevant."
        },
        {"role": "user", "content": user_prompt}
    ]

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={"type": "json_object"}
    )

    reply = response.choices[0].message.content
    data = json.loads(reply)
    order = data.get("order", list(range(1, len(chunks) + 1)))

    reranked = []
    for i in order:
        if 1 <= i <= len(chunks):
            reranked.append(chunks[i - 1])
    return reranked


# -----------------------------
# FETCH CONTEXT (FULL PIPELINE)
# -----------------------------
def fetch_context(original_question, history=[]):
    # Step 1: Rewrite query
    rewritten = rewrite_query(original_question, history)
    print(f"Rewritten query: {rewritten}")

    # Step 2: Dual retrieval
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten)
    chunks = merge_chunks(chunks1, chunks2)

    # Step 3: Rerank
    reranked = rerank(original_question, chunks)
    return reranked[:FINAL_K]


# -----------------------------
# ANSWER QUESTION
# -----------------------------
@retry(wait=wait)
def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    chunks = fetch_context(question, history)

    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}"
        for chunk in chunks
    )

    system_prompt = SYSTEM_PROMPT.format(context=context)

    messages = (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages
    )

    return response.choices[0].message.content, chunks