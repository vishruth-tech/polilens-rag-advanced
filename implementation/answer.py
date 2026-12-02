from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from pydantic import BaseModel, Field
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

ROOT_DIR = Path(__file__).parent.parent
DB_NAME = str(ROOT_DIR / "preprocessed_db")
DEMO_DB_NAME = str(ROOT_DIR / "demo_db")

RETRIEVAL_K = 20
FINAL_K = 10

wait = wait_exponential(multiplier=1, min=10, max=240)

# Groq client
groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=BASE_URL
)


# -----------------------------
# EMBEDDING LOADER (PyTorch or Lightweight ONNX fallback for cloud free tier)
# -----------------------------
def _build_embedder():
    use_lightweight = os.getenv("LIGHTWEIGHT_EMBEDDINGS", "0") == "1"
    if not use_lightweight:
        try:
            from sentence_transformers import SentenceTransformer

            st_model = SentenceTransformer("all-MiniLM-L6-v2")
            return lambda text: st_model.encode([text]).tolist()[0]
        except ImportError:
            pass

    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    ef = DefaultEmbeddingFunction()
    return lambda text: [float(x) for x in ef([text])[0]]


_embed_query = _build_embedder()


# -----------------------------
# CHROMADB STORE (prefer local preprocessed_db, fallback to pre-built demo_db)
# -----------------------------
def _load_collection():
    primary_client = PersistentClient(path=DB_NAME)
    primary_col = primary_client.get_or_create_collection("docs")
    if primary_col.count() > 0:
        return primary_col

    if Path(DEMO_DB_NAME).exists():
        demo_client = PersistentClient(path=DEMO_DB_NAME)
        demo_col = demo_client.get_or_create_collection("langchain")
        if demo_col.count() > 0:
            return demo_col

    return primary_col


collection = _load_collection()

# -----------------------------
# SYSTEM PROMPT
# -----------------------------
SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing PoliLens — an AI-powered insurance company (whose internal knowledge-base documents also refer to the company as Insurellm).
You are chatting with a user about PoliLens / Insurellm.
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
    vector = _embed_query(question)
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
