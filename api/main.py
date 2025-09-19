"""
Production-ready FastAPI application for Mini RAG + Reranker system.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import sys
import os
import time
import logging
from datetime import datetime

# Add the parent directory to the path to import search modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search.baseline import fetch_chunks
from search.reranker import rerank

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Mini RAG + Reranker API", 
    description="Production-ready RAG system with baseline vector search and hybrid reranking",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
THRESHOLD = 0.4


class QueryRequest(BaseModel):
    q: str = Field(..., description="The search query", min_length=1, max_length=500)
    k: int = Field(default=5, description="Number of results to return", ge=1, le=20)
    mode: str = Field(default="baseline", description="Search mode: 'baseline' or 'reranker'")


class ContextResponse(BaseModel):
    chunk: str
    doc_name: str
    title: str
    url: str
    score: float
    chunk_id: Optional[str] = None
    word_count: Optional[int] = None
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None


class AskResponse(BaseModel):
    answer: Optional[str]
    contexts: List[ContextResponse]
    reranker_used: bool
    reason: Optional[str] = None
    query_time_ms: float
    timestamp: str


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Mini RAG API",
        "endpoints": {
            "/ask": "POST - Ask a question",
            "/docs": "GET - API documentation"
        }
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: QueryRequest):
    """
    Ask a question and get an answer with contexts.
    
    Args:
        request: QueryRequest containing query, k, and mode
        
    Returns:
        AskResponse with answer, contexts, and metadata
    """
    start_time = time.time()
    
    try:
        # Validate mode
        if request.mode not in ["baseline", "reranker"]:
            raise HTTPException(status_code=400, detail="Mode must be 'baseline' or 'reranker'")
        
        logger.info(f"Processing query: '{request.q}' with mode: {request.mode}")
        
        # Get baseline results
        candidates = fetch_chunks(request.q, top_k=request.k)
        
        reranker_used = False
        
        # Apply reranker if requested
        if request.mode == "reranker" and candidates:
            candidates = rerank(request.q, candidates)
            reranker_used = True
        
        # Check if we have any results
        if not candidates:
            query_time = (time.time() - start_time) * 1000
            return AskResponse(
                answer=None,
                contexts=[],
                reranker_used=reranker_used,
                reason="No results found",
                query_time_ms=query_time,
                timestamp=datetime.utcnow().isoformat() + "Z"
            )
        
        # Get the best result
        best_candidate = candidates[0]
        best_score = best_candidate["score"]
        
        # Check threshold for abstention
        if best_score < THRESHOLD:
            query_time = (time.time() - start_time) * 1000
            return AskResponse(
                answer=None,
                contexts=[],
                reranker_used=reranker_used,
                reason="Low confidence",
                query_time_ms=query_time,
                timestamp=datetime.utcnow().isoformat() + "Z"
            )
        
        # Format contexts
        contexts = [
            ContextResponse(
                chunk=candidate["chunk"],
                doc_name=candidate["doc_name"],
                title=candidate["title"],
                url=candidate["url"],
                score=candidate["score"],
                chunk_id=candidate.get("chunk_id"),
                word_count=candidate.get("word_count"),
                vector_score=candidate.get("vector_score"),
                bm25_score=candidate.get("bm25_score")
            )
            for candidate in candidates
        ]
        
        query_time = (time.time() - start_time) * 1000
        
        # Return the best chunk as the answer
        return AskResponse(
            answer=best_candidate["chunk"],
            contexts=contexts,
            reranker_used=reranker_used,
            query_time_ms=query_time,
            timestamp=datetime.utcnow().isoformat() + "Z"
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
