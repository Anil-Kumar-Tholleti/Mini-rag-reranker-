"""
Production-ready baseline vector search implementation for Mini RAG system.
Uses FAISS for efficient similarity search and SQLite for chunk storage.
"""

import json
import sqlite3
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import faiss
from pathlib import Path


class ProductionBaselineSearch:
    def __init__(self, db_path: str = "data/chunks.db", index_path: str = "data/faiss_index"):
        """Initialize the production baseline search."""
        self.db_path = db_path
        self.index_path = index_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load sources metadata
        self.sources = self._load_sources()
        
        # Initialize FAISS index
        self.index = None
        self.chunk_ids = []
        self.embedding_dim = 384  # all-MiniLM-L6-v2 dimension
        
        # Load or create FAISS index
        self._load_or_create_index()
    
    def _load_sources(self) -> Dict[str, Dict[str, str]]:
        """Load sources metadata from sources.json."""
        sources_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sources.json')
        with open(sources_path, 'r') as f:
            return json.load(f)
    
    def _load_or_create_index(self):
        """Load existing FAISS index or create a new one."""
        index_file = f"{self.index_path}.faiss"
        ids_file = f"{self.index_path}_ids.pkl"
        
        if os.path.exists(index_file) and os.path.exists(ids_file):
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(index_file)
            with open(ids_file, 'rb') as f:
                self.chunk_ids = pickle.load(f)
            print(f"✓ Loaded index with {len(self.chunk_ids)} chunks")
        else:
            print("Creating new FAISS index...")
            self._create_index()
    
    def _create_index(self):
        """Create FAISS index from database chunks."""
        if not os.path.exists(self.db_path):
            print(f"Database not found: {self.db_path}")
            print("Please run PDF ingestion first: python -m search.ingest_pdfs")
            return
        
        # Get all chunks from database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT chunk_id, chunk_text FROM chunks ORDER BY chunk_id')
        chunks_data = cursor.fetchall()
        conn.close()
        
        if not chunks_data:
            print("No chunks found in database")
            return
        
        print(f"Computing embeddings for {len(chunks_data)} chunks...")
        
        # Compute embeddings
        chunk_texts = [chunk[1] for chunk in chunks_data]
        embeddings = self.model.encode(chunk_texts, show_progress_bar=True)
        
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        self.chunk_ids = [chunk[0] for chunk in chunks_data]
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
        # Save index and IDs
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, f"{self.index_path}.faiss")
        with open(f"{self.index_path}_ids.pkl", 'wb') as f:
            pickle.dump(self.chunk_ids, f)
        
        print(f"✓ Created and saved FAISS index with {len(self.chunk_ids)} chunks")
    
    def _get_chunk_from_db(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Get chunk data from SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT chunk_id, doc_name, chunk_text, chunk_index, word_count 
            FROM chunks 
            WHERE chunk_id = ?
        ''', (chunk_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'chunk_id': result[0],
                'doc_name': result[1],
                'chunk': result[2],
                'chunk_index': result[3],
                'word_count': result[4]
            }
        return None
    
    def fetch_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most similar chunks for a given query using FAISS.
        
        Args:
            query: The search query
            top_k: Number of top results to return
            
        Returns:
            List of enriched chunk dictionaries with metadata and scores
        """
        if self.index is None or not self.chunk_ids:
            print("FAISS index not available")
            return []
        
        # Compute query embedding
        query_embedding = self.model.encode([query])
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.chunk_ids)))
        
        # Build enriched results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
                
            chunk_id = self.chunk_ids[idx]
            chunk_data = self._get_chunk_from_db(chunk_id)
            
            if chunk_data:
                doc_name = chunk_data["doc_name"]
                source_info = self.sources.get(doc_name, {"title": "Unknown", "url": ""})
                
                enriched_chunk = {
                    "chunk": chunk_data["chunk"],
                    "doc_name": doc_name,
                    "title": source_info["title"],
                    "url": source_info["url"],
                    "score": float(score),
                    "chunk_id": chunk_id,
                    "word_count": chunk_data["word_count"]
                }
                results.append(enriched_chunk)
        
        return results


# Global instance for module-level access
baseline_search = ProductionBaselineSearch()


def fetch_chunks(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Module-level function to fetch chunks using production baseline search.
    
    Args:
        query: The search query
        top_k: Number of top results to return
        
    Returns:
        List of enriched chunk dictionaries
    """
    return baseline_search.fetch_chunks(query, top_k)
