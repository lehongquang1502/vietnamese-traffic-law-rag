from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Optional[List[str]] = None
) -> RecursiveCharacterTextSplitter:
    """Instantiate a RecursiveCharacterTextSplitter optimized for Vietnamese text."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
        
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators
    )

def split_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Optional[List[str]] = None
) -> List[Document]:
    """Split a list of documents into chunks."""
    splitter = create_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators
    )
    return splitter.split_documents(documents)

def calculate_chunk_stats(chunks: List[Document]) -> Dict[str, Any]:
    """Calculate summary statistics for a collection of chunks."""
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_length": 0.0,
            "min_length": 0,
            "max_length": 0
        }
    lengths = [len(c.page_content) for c in chunks]
    return {
        "total_chunks": len(chunks),
        "avg_length": sum(lengths) / len(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths)
    }

