"""
Production-ready hybrid reranker implementation for Mini RAG system.
Combines vector similarity with BM25 keyword matching.
"""

import numpy as np
import os
import json
import sqlite3
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import re


class ProductionHybridReranker:
    def __init__(self, db_path: str = "data/chunks.db"):
        """Initialize the production hybrid reranker."""
        self.db_path = db_path
        self.bm25 = None
        self.chunk_ids = []
        self.chunk_texts = []
        self._initialize_bm25()
    
    def _load_chunks_from_db(self) -> List[tuple]:
        """Load chunks from SQLite database."""
        if not os.path.exists(self.db_path):
            print(f"Database not found: {self.db_path}")
            return []
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT chunk_id, chunk_text FROM chunks ORDER BY chunk_id')
        chunks_data = cursor.fetchall()
        conn.close()
        
        return chunks_data
    
    def _initialize_bm25(self):
        """Initialize BM25 with chunks from database."""
        chunks_data = self._load_chunks_from_db()
        
        if not chunks_data:
            print("No chunks available for BM25 initialization")
            return
        
        self.chunk_ids = [chunk[0] for chunk in chunks_data]
        self.chunk_texts = [chunk[1] for chunk in chunks_data]
        
        # Tokenize chunks for BM25
        tokenized_chunks = [self._tokenize(chunk) for chunk in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_chunks)
        
        print(f"✓ Initialized BM25 with {len(self.chunk_texts)} chunks")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25."""
        # Convert to lowercase and split on whitespace and punctuation
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text.split()
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to 0-1 range."""
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [(score - min_score) / (max_score - min_score) for score in scores]
    
    def rerank(self, query: str, candidates: List[Dict[str, Any]], alpha: float = 0.6) -> List[Dict[str, Any]]:
        """
        Rerank candidates using hybrid scoring (vector + BM25).
        
        Args:
            query: The search query
            candidates: List of candidate chunks from baseline search
            alpha: Weight for vector score (1-alpha for BM25 score)
            
        Returns:
            Reranked list of chunks with updated scores
        """
        if not candidates or self.bm25 is None:
            return candidates
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores for each candidate
        bm25_scores = []
        for candidate in candidates:
            chunk_id = candidate.get("chunk_id")
            if chunk_id and chunk_id in self.chunk_ids:
                chunk_idx = self.chunk_ids.index(chunk_id)
                score = self.bm25.get_scores(tokenized_query)[chunk_idx]
                bm25_scores.append(score)
            else:
                # Fallback: find by chunk text
                chunk_text = candidate["chunk"]
                if chunk_text in self.chunk_texts:
                    chunk_idx = self.chunk_texts.index(chunk_text)
                    score = self.bm25.get_scores(tokenized_query)[chunk_idx]
                    bm25_scores.append(score)
                else:
                    bm25_scores.append(0.0)
        
        # Normalize BM25 scores to 0-1 range
        normalized_bm25_scores = self._normalize_scores(bm25_scores)
        
        # Get original vector scores
        original_scores = [candidate["score"] for candidate in candidates]
        
        # Combine scores using weighted average
        combined_scores = []
        for i, candidate in enumerate(candidates):
            combined_score = alpha * original_scores[i] + (1 - alpha) * normalized_bm25_scores[i]
            combined_scores.append(combined_score)
        
        # Create new candidates with updated scores
        reranked_candidates = []
        for i, candidate in enumerate(candidates):
            reranked_candidate = candidate.copy()
            reranked_candidate["score"] = combined_scores[i]
            reranked_candidate["vector_score"] = original_scores[i]
            reranked_candidate["bm25_score"] = normalized_bm25_scores[i]
            reranked_candidates.append(reranked_candidate)
        
        # Sort by combined score (descending)
        reranked_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        return reranked_candidates


# Global instance for module-level access
hybrid_reranker = ProductionHybridReranker()


def rerank(query: str, candidates: List[Dict[str, Any]], alpha: float = 0.6) -> List[Dict[str, Any]]:
    """
    Module-level function to rerank candidates using hybrid scoring.
    
    Args:
        query: The search query
        candidates: List of candidate chunks from baseline search
        alpha: Weight for vector score (1-alpha for BM25 score)
        
    Returns:
        Reranked list of chunks with updated scores
    """
    return hybrid_reranker.rerank(query, candidates, alpha)
