import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEFAULT_PDF_PATH,
    CHROMA_DB_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME
)
from src.document_loader import load_pdf
from src.text_splitter import split_documents, calculate_chunk_stats
from src.vectorstore import create_vectorstore

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    print("=" * 70)
    print("🚀 DAY 3: BUILD VECTOR DATABASE & EMBEDDING INGESTION")
    print("=" * 70)

    # 1. Document Loading
    print(f"\n📖 [1/3] Loading PDF from '{DEFAULT_PDF_PATH.name}'...")
    if not DEFAULT_PDF_PATH.exists():
        print(f"❌ File not found: {DEFAULT_PDF_PATH}")
        sys.exit(1)
        
    pages = load_pdf(DEFAULT_PDF_PATH)
    print(f"✅ Loaded {len(pages)} pages successfully.")

    # 2. Text Splitting
    print(f"\n✂️ [2/3] Chunking text (chunk_size={DEFAULT_CHUNK_SIZE}, overlap={DEFAULT_CHUNK_OVERLAP})...")
    chunks = split_documents(
        pages,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP
    )
    stats = calculate_chunk_stats(chunks)
    print(f"✅ Generated {stats['total_chunks']} chunks (Avg length: {stats['avg_length']:.1f} chars).")

    # 3. Vector Embeddings & ChromaDB Storage
    print(f"\n🧠 [3/3] Generating embeddings via '{EMBEDDING_MODEL_NAME}' & saving to ChromaDB...")
    print(f"📂 Target directory: {CHROMA_DB_DIR}")
    print("⏳ This may take a minute depending on network speed...")
    
    start_time = time.time()
    try:
        create_vectorstore(
            documents=chunks,
            persist_directory=CHROMA_DB_DIR,
            reindex=True
        )
        elapsed = time.time() - start_time
        print(f"\n🎉 SUCCESS! Ingested {len(chunks)} vectors into ChromaDB in {elapsed:.2f} seconds.")
        print(f"📁 ChromaDB persistent files saved at: {CHROMA_DB_DIR}")
    except Exception as e:
        print(f"\n❌ Error building vectorstore: {e}")
        sys.exit(1)

    print("=" * 70)
    print("👉 Next step: Run 'uv run python scripts/test_semantic_search.py' to verify retrieval!")
    print("=" * 70)

if __name__ == "__main__":
    main()

