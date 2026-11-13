import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_PDF_PATH
from src.document_loader import load_pdf
from src.text_splitter import split_documents, calculate_chunk_stats

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    if not DEFAULT_PDF_PATH.exists():
        print(f"❌ Không tìm thấy file: {DEFAULT_PDF_PATH}")
        return

    print("=" * 70)
    print("🚀 DOCUMENT LOADING & TEXT CHUNKING EVALUATION")
    print("=" * 70)

    # 1. Loading
    print(f"\n📖 [1/2] Loading PDF document: {DEFAULT_PDF_PATH.name}...")
    pages = load_pdf(DEFAULT_PDF_PATH)
    total_chars = sum(len(p.page_content) for p in pages)
    print(f"✅ Successfully loaded {len(pages)} pages ({total_chars:,} total characters).")

    # 2. Chunking evaluation configurations
    configs = [
        {"name": "Config 1 (Small)", "chunk_size": 600, "chunk_overlap": 100},
        {"name": "Config 2 (Medium)", "chunk_size": 1000, "chunk_overlap": 150},
        {"name": "Config 3 (Large)", "chunk_size": 1500, "chunk_overlap": 200},
    ]

    print("\n✂️ [2/2] Running text splitting benchmarks across configurations...")
    print("\n" + "=" * 70)
    print(f"{'Configuration':<35} | {'Chunks':<8} | {'Avg Len':<10} | {'Min - Max':<15}")
    print("-" * 75)

    for cfg in configs:
        chunks = split_documents(pages, chunk_size=cfg["chunk_size"], chunk_overlap=cfg["chunk_overlap"])
        stats = calculate_chunk_stats(chunks)
        label = f"{cfg['name']} (s={cfg['chunk_size']}, o={cfg['chunk_overlap']})"
        print(f"{label:<35} | {stats['total_chunks']:<8} | {stats['avg_length']:<10.1f} | {stats['min_length']} - {stats['max_length']}")

    print("=" * 75)
    print("✅ Benchmark complete. Recommended config for Vector DB: chunk_size=1000, chunk_overlap=150.")

if __name__ == "__main__":
    main()

