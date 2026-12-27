import time
from typing import Literal
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.app.retriever import HybridRetriever
from backend.app.verifier import EntityAwareVerifier
from backend.app.generator import GroundedGenerator

app = FastAPI(title="VedaCite — Verified Clinical RAG")

# Allows your Next.js frontend (localhost:3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = HybridRetriever()
verifier = EntityAwareVerifier()
generator = GroundedGenerator()


class VerifyRequest(BaseModel):
    query: str
    draft_answer: str
    top_k: int = 3


class AskRequest(BaseModel):
    query: str
    top_k: int = 3
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"


@app.get("/")
def root():
    return {"status": "ok", "service": "VedaCite — Verified Clinical RAG"}


@app.get("/search")
def search_guidelines(
    q: str = Query(..., description="Clinical question"),
    top_k: int = 5,
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid",
):
    results = retriever.search(q, top_k=top_k, mode=mode)
    return {"query": q, "mode": mode, "results": results}


@app.post("/verify")
def verify_draft(payload: VerifyRequest):
    chunks = retriever.search(payload.query, top_k=payload.top_k, mode="hybrid")
    if not chunks:
        return {
            "safe_answer": "Insufficient verified guideline evidence.",
            "claim_audit": [],
            "sources": [],
        }

    audit = verifier.verify_response(payload.draft_answer, chunks)
    return {
        "query": payload.query,
        **audit,
        "sources": chunks,
    }


@app.post("/ask")
def ask_vedacite(payload: AskRequest):
    t0 = time.perf_counter()

    # 1. Hybrid Retrieval
    chunks = retriever.search(payload.query, top_k=payload.top_k, mode=payload.mode)
    if not chunks:
        return {
            "query": payload.query,
            "draft_answer": "",
            "safe_answer": "Insufficient verified guideline evidence to answer safely.",
            "verified_count": 0,
            "partial_count": 0,
            "blocked_count": 0,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "claim_audit": [],
            "sources": [],
        }

    # 2. Grounded LLM Draft (Groq openai/gpt-oss-120b)
    draft_answer = generator.generate(payload.query, chunks)

    # 3. Entity-Aware NLI Verification Gate
    audit = verifier.verify_response(draft_answer, chunks)

    return {
        "query": payload.query,
        "mode": payload.mode,
        "draft_answer": draft_answer,
        **audit,
        "latency_sec": round(time.perf_counter() - t0, 2),
        "sources": chunks,
    }