import shutil
import time
from pathlib import Path
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL_NAME,
    CHROMA_DB_DIR,
    TOP_K_RETRIEVAL
)

def get_embedding_function() -> GoogleGenerativeAIEmbeddings:
    """Instantiate and return the Google Generative AI embeddings model."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not configured in .env file.")
        
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        google_api_key=GOOGLE_API_KEY
    )

def create_vectorstore(
    documents: List[Document],
    persist_directory: Path = CHROMA_DB_DIR,
    reindex: bool = False,
    batch_size: int = 70
) -> Chroma:
    """
    Create and persist a Chroma vector store from a list of Document objects.
    Batches document ingestion with rate-limit handling (respecting 100 RPM Free Tier limit).
    """
    persist_dir_str = str(persist_directory)
    embeddings = get_embedding_function()

    if reindex and persist_directory.exists():
        shutil.rmtree(persist_directory)

    vectorstore = Chroma(
        persist_directory=persist_dir_str,
        embedding_function=embeddings
    )

    total_docs = len(documents)
    i = 0
    while i < total_docs:
        batch = documents[i : i + batch_size]
        try:
            vectorstore.add_documents(batch)
            i += len(batch)
            print(f"   -> Đã index {i}/{total_docs} chunks vào ChromaDB...")
            if i < total_docs:
                print("   ⏳ Đang đợi 30s giữa các batch để tuân thủ hạn mức Free Tier (100 RPM)...")
                time.sleep(30)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                print("   ⚠️ Chạm ngưỡng 100 RPM của Google AI Studio Free Tier. Đang tự động nghỉ 35s...")
                time.sleep(35)
            else:
                raise e

    return vectorstore

def load_vectorstore(
    persist_directory: Path = CHROMA_DB_DIR
) -> Chroma:
    """Load an existing local Chroma vector database."""
    persist_dir_str = str(persist_directory)
    if not persist_directory.exists():
        raise FileNotFoundError(
            f"Chroma database not found at '{persist_dir_str}'. "
            "Please run 'uv run python scripts/build_vectorstore.py' first."
        )

    embeddings = get_embedding_function()
    return Chroma(
        persist_directory=persist_dir_str,
        embedding_function=embeddings
    )

def similarity_search(
    query: str,
    vectorstore: Chroma,
    k: int = TOP_K_RETRIEVAL
) -> List[Document]:
    """Retrieve top-k most similar document chunks for a given query."""
    return vectorstore.similarity_search(query, k=k)

def similarity_search_with_scores(
    query: str,
    vectorstore: Chroma,
    k: int = TOP_K_RETRIEVAL
) -> List[Tuple[Document, float]]:
    """Retrieve top-k similar chunks along with their similarity/relevance scores."""
    return vectorstore.similarity_search_with_score(query, k=k)
