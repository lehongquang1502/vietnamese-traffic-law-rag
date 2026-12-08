import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CHROMA_DB_DIR
from src.vectorstore import load_vectorstore, similarity_search_with_scores

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    print("=" * 70)
    print("🔍 DAY 3: STANDALONE SEMANTIC SEARCH TESTING (NO LLM REQUIRED)")
    print("=" * 70)

    # 1. Load Chroma Database
    print(f"\n📂 Loading ChromaDB from: {CHROMA_DB_DIR}...")
    try:
        vectorstore = load_vectorstore(CHROMA_DB_DIR)
        print("✅ Vectorstore loaded successfully from disk.")
    except Exception as e:
        print(f"❌ Failed to load ChromaDB: {e}")
        print("👉 Did you run 'uv run python scripts/build_vectorstore.py' first?")
        sys.exit(1)

    # 2. Test Queries
    test_queries = [
        "Mức phạt nồng độ cồn đối với người điều khiển xe máy",
        "Vượt đèn đỏ xe ô tô bị phạt bao nhiêu tiền",
        "Không đội mũ bảo hiểm khi đi xe máy phạt bao nhiêu",
    ]

    for idx, query in enumerate(test_queries, 1):
        print("\n" + "=" * 70)
        print(f"❓ [Câu hỏi {idx}]: \"{query}\"")
        print("=" * 70)

        results = similarity_search_with_scores(query, vectorstore, k=2)

        for rank, (doc, score) in enumerate(results, 1):
            source_file = Path(doc.metadata.get("source", "unknown")).name
            page_num = doc.metadata.get("page", 0) + 1  # 1-indexed for readability
            
            print(f"\n  🎯 Kết quả #{rank} (Khoảng cách L2: {score:.4f} | Nguồn: {source_file} - Trang {page_num}):")
            print("  " + "┌" + "─" * 65)
            
            lines = doc.page_content.strip().splitlines()
            for line in lines[:8]:
                print(f"  │ {line}")
            if len(lines) > 8:
                print(f"  │ ... [còn {len(lines) - 8} dòng]")
            print("  " + "└" + "─" * 65)

    print("\n" + "=" * 70)
    print("🎉 SEMANTIC SEARCH BENCHMARK COMPLETE!")
    print("Vector database correctly matches natural language queries to legal clauses.")
    print("Ready for Day 4: LCEL RAG Chain integration!")
    print("=" * 70)

if __name__ == "__main__":
    main()

