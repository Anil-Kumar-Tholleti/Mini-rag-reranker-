"""
Production-ready PDF ingestion pipeline for Mini RAG system.
Extracts text from PDFs, chunks them, and stores in SQLite database.
"""

import os
import json
import sqlite3
import hashlib
import re
from typing import List, Dict, Any, Optional
import PyPDF2
import pdfplumber
from pathlib import Path


class ProductionPDFIngester:
    def __init__(self, pdfs_dir: str = "data/pdfs/industrial-safety-pdfs", db_path: str = "data/chunks.db"):
        """Initialize the production PDF ingester."""
        self.pdfs_dir = pdfs_dir
        self.db_path = db_path
        self.sources = {}
        
        # Create database directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        # Load sources metadata
        self._load_sources()
    
    def _init_database(self):
        """Initialize SQLite database for storing chunks."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create chunks table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                doc_name TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                word_count INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                file_hash TEXT
            )
        ''')
        
        # Create indexes separately
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_doc_name ON chunks (doc_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_chunk_id ON chunks (chunk_id)')
        
        # Create embeddings table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (chunk_id) REFERENCES chunks (chunk_id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def _load_sources(self):
        """Load sources metadata from sources.json."""
        sources_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sources.json')
        if os.path.exists(sources_path):
            with open(sources_path, 'r', encoding='utf-8') as f:
                self.sources = json.load(f)
        else:
            print(f"Sources file not found at {sources_path}")
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of a file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def _is_file_processed(self, file_path: str) -> bool:
        """Check if a file has already been processed."""
        file_hash = self._calculate_file_hash(file_path)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM chunks WHERE file_hash = ?', (file_hash,))
        count = cursor.fetchone()[0]
        
        conn.close()
        return count > 0
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Remove very short lines that are likely headers/footers
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if len(line) > 15:  # Keep lines longer than 15 characters
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks using word boundaries."""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if chunk_text.strip() and len(chunk_text.strip()) > 50:
                chunks.append(chunk_text.strip())
        
        return chunks
    
    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from a PDF file with multiple fallback methods."""
        text = ""
        
        # Method 1: Try pdfplumber (better for complex layouts)
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            
            if text.strip():
                return text.strip()
        except Exception as e:
            print(f"pdfplumber failed for {os.path.basename(pdf_path)}: {e}")
        
        # Method 2: Fallback to PyPDF2
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            print(f"PyPDF2 failed for {os.path.basename(pdf_path)}: {e}")
        
        return text.strip()
    
    def _process_pdf(self, pdf_path: str) -> int:
        """Process a single PDF file and store chunks in database."""
        filename = os.path.basename(pdf_path)
        
        # Skip if already processed
        if self._is_file_processed(pdf_path):
            print(f"✓ {filename} already processed, skipping")
            return 0
        
        print(f"Processing {filename}...")
        
        # Extract text
        text = self._extract_text_from_pdf(pdf_path)
        if not text:
            print(f"  ⚠ No text extracted from {filename}")
            return 0
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Chunk text
        text_chunks = self._chunk_text(cleaned_text)
        
        if not text_chunks:
            print(f"  ⚠ No valid chunks created from {filename}")
            return 0
        
        # Store chunks in database
        file_hash = self._calculate_file_hash(pdf_path)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        chunks_stored = 0
        for i, chunk_text in enumerate(text_chunks):
            chunk_id = f"{filename}_{i}"
            
            try:
                cursor.execute('''
                    INSERT OR REPLACE INTO chunks 
                    (chunk_id, doc_name, chunk_text, chunk_index, word_count, file_hash)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    chunk_id,
                    filename,
                    chunk_text,
                    i,
                    len(chunk_text.split()),
                    file_hash
                ))
                chunks_stored += 1
            except sqlite3.IntegrityError:
                print(f"  ⚠ Chunk {chunk_id} already exists")
        
        conn.commit()
        conn.close()
        
        print(f"  ✓ Created {chunks_stored} chunks from {filename}")
        return chunks_stored
    
    def process_all_pdfs(self) -> Dict[str, int]:
        """Process all PDF files in the directory."""
        if not os.path.exists(self.pdfs_dir):
            print(f"PDFs directory not found: {self.pdfs_dir}")
            return {}
        
        pdf_files = [f for f in os.listdir(self.pdfs_dir) 
                    if f.lower().endswith('.pdf') and not f.startswith('.')]
        
        if not pdf_files:
            print(f"No PDF files found in {self.pdfs_dir}")
            return {}
        
        print(f"Found {len(pdf_files)} PDF files to process")
        print("=" * 60)
        
        results = {}
        total_chunks = 0
        
        for pdf_file in sorted(pdf_files):
            pdf_path = os.path.join(self.pdfs_dir, pdf_file)
            chunks_count = self._process_pdf(pdf_path)
            results[pdf_file] = chunks_count
            total_chunks += chunks_count
        
        print("=" * 60)
        print(f"Processing complete! Total chunks created: {total_chunks}")
        
        return results
    
    def get_chunks_count(self) -> int:
        """Get total number of chunks in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM chunks')
        count = cursor.fetchone()[0]
        conn.close()
        return count
    
    def get_documents_summary(self) -> Dict[str, int]:
        """Get summary of documents and their chunk counts."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT doc_name, COUNT(*) as chunk_count 
            FROM chunks 
            GROUP BY doc_name 
            ORDER BY doc_name
        ''')
        results = dict(cursor.fetchall())
        conn.close()
        return results


def main():
    """Main function to run the production ingestion pipeline."""
    print("Production PDF Ingestion Pipeline")
    print("=" * 60)
    
    ingester = ProductionPDFIngester()
    
    # Process all PDFs
    results = ingester.process_all_pdfs()
    
    # Show summary
    print("\nSummary:")
    print("-" * 40)
    summary = ingester.get_documents_summary()
    for doc_name, chunk_count in summary.items():
        title = ingester.sources.get(doc_name, {}).get('title', 'Unknown')
        print(f"  {doc_name}: {chunk_count} chunks")
        print(f"    Title: {title}")
    
    print(f"\nTotal chunks in database: {ingester.get_chunks_count()}")


if __name__ == "__main__":
    main()