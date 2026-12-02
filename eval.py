"""Retrieval quality evaluation comparing single-query baseline vs. query rewriting + dual retrieval + LLM re-ranking."""

import os
import sys
import time
from pathlib import Path
from chromadb import PersistentClient
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)

import implementation.answer as ans_mod

EVAL_CASES = [
    {
        "question": "When was Insurellm founded and how many employees did it have at its peak in 2020?",
        "history": [],
        "expected_source": "company/about.md",
    },
    {
        "question": "How much does Carllm cost for the Professional Tier?",
        "history": [],
        "expected_source": "products/Carllm.md",
    },
    {
        "question": "What are the requirements for the Senior Full Stack Engineer role?",
        "history": [],
        "expected_source": "company/careers.md",
    },
    {
        "question": "What is Avery Lancaster's current salary and date of birth?",
        "history": [],
        "expected_source": "employees/Avery Lancaster.md",
    },
    {
        "question": "What did her 2021 performance review say about remote work?",
        "history": [
            {"role": "user", "content": "Who is Avery Lancaster?"},
            {"role": "assistant", "content": "Avery Lancaster is the Co-Founder and CEO of Insurellm."},
        ],
        "expected_source": "employees/Avery Lancaster.md",
    },
    {
        "question": "How much does Apex Reinsurance pay per month under their Rellm contract?",
        "history": [],
        "expected_source": "Contract with Apex Reinsurance for Rellm",
    },
    {
        "question": "What is the cancellation notice period in that agreement?",
        "history": [
            {"role": "user", "content": "Tell me about the Apex Reinsurance contract for Rellm."},
            {"role": "assistant", "content": "Apex Reinsurance has a 12-month Rellm agreement with Insurellm."},
        ],
        "expected_source": "Contract with Apex Reinsurance for Rellm",
    },
    {
        "question": "When did Alex Chen join the company and what was his 2023 rating?",
        "history": [],
        "expected_source": "employees/Alex Chen.md",
    },
    {
        "question": "How does Claimllm use computer vision for damage assessment?",
        "history": [],
        "expected_source": "products/Claimllm.md",
    },
    {
        "question": "What are the pricing plans for Rellm?",
        "history": [],
        "expected_source": "products/Rellm.md",
    },
    {
        "question": "How much is the Basic Tier vs Enterprise Tier for it?",
        "history": [
            {"role": "user", "content": "Tell me about Carllm auto insurance."},
            {"role": "assistant", "content": "Carllm is Insurellm's AI-powered auto insurance portal."},
        ],
        "expected_source": "products/Carllm.md",
    },
    {
        "question": "What core values guide the company's engineering and customer work?",
        "history": [],
        "expected_source": "company/careers.md",
    },
]


def find_rank(chunks, expected_substr: str):
    for idx, chunk in enumerate(chunks, start=1):
        src = chunk.metadata.get("source", "").replace("\\", "/")
        if expected_substr.lower() in src.lower():
            return idx
    return None


def main():
    # Allow overriding ChromaDB path/collection if testing against an existing store
    db_path = os.getenv("EVAL_CHROMA_PATH")
    col_name = os.getenv("EVAL_CHROMA_COLLECTION", "docs")
    if db_path:
        ans_mod.collection = PersistentClient(db_path).get_collection(col_name)

    if ans_mod.collection.count() == 0:
        raise RuntimeError(
            "Vector store is empty. Run `uv run python implementation/ingest.py` first "
            "or set EVAL_CHROMA_PATH / EVAL_CHROMA_COLLECTION."
        )

    base_hits_5, base_hits_10, base_rr, base_top1 = 0, 0, [], 0
    adv_hits_5, adv_hits_10, adv_rr, adv_top1 = 0, 0, [], 0

    for idx, case in enumerate(EVAL_CASES, 1):
        q, hist, exp = case["question"], case["history"], case["expected_source"]

        b_rank = find_rank(ans_mod.fetch_context_unranked(q)[:10], exp)
        t0 = time.perf_counter()
        a_rank = find_rank(ans_mod.fetch_context(q, hist), exp)
        dt = time.perf_counter() - t0

        if b_rank is not None:
            base_hits_5 += b_rank <= 5
            base_hits_10 += b_rank <= 10
            base_top1 += b_rank == 1
            base_rr.append(1.0 / b_rank)
        else:
            base_rr.append(0.0)

        if a_rank is not None:
            adv_hits_5 += a_rank <= 5
            adv_hits_10 += a_rank <= 10
            adv_top1 += a_rank == 1
            adv_rr.append(1.0 / a_rank)
        else:
            adv_rr.append(0.0)

        print(f"[{idx:02d}] Baseline rank={b_rank} | Advanced rank={a_rank} | {dt:.2f}s | {q[:55]}", flush=True)
        time.sleep(1.5)

    n = len(EVAL_CASES)
    print("\n=== SUMMARY ===")
    print(f"Baseline (Raw Vector K=10)       : Top-1={base_top1}/{n} ({base_top1/n*100:.1f}%), Hit@5={base_hits_5}/{n} ({base_hits_5/n*100:.1f}%), Hit@10={base_hits_10}/{n} ({base_hits_10/n*100:.1f}%), MRR@10={sum(base_rr)/n:.3f}")
    print(f"Advanced (Rewrite+Dual+Rerank)   : Top-1={adv_top1}/{n} ({adv_top1/n*100:.1f}%), Hit@5={adv_hits_5}/{n} ({adv_hits_5/n*100:.1f}%), Hit@10={adv_hits_10}/{n} ({adv_hits_10/n*100:.1f}%), MRR@10={sum(adv_rr)/n:.3f}")


if __name__ == "__main__":
    main()
