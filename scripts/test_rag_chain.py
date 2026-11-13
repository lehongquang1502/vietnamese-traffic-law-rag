import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CHROMA_DB_DIR, TOP_K_RETRIEVAL
from src.vectorstore import load_vectorstore
from src.rag_chain import build_rag_chain_with_sources

# Ensure clean UTF-8 console output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    print("=" * 75, flush=True)
    print("🚀 DAY 4: TESTING COMPLETE END-TO-END LCEL RAG PIPELINE", flush=True)
    print("=" * 75, flush=True)

    # 1. Load Vectorstore
    print(f"\n📂 Loading ChromaDB from '{CHROMA_DB_DIR}'...", flush=True)
    try:
        vectorstore = load_vectorstore(CHROMA_DB_DIR)
        print("✅ Vectorstore loaded successfully.", flush=True)
    except Exception as e:
        print(f"❌ Error loading ChromaDB: {e}", flush=True)
        sys.exit(1)

    # 2. Build RAG Chain
    print("\n🔗 Building LCEL Chain (Retriever -> Prompt -> Gemini LLM -> Output)...", flush=True)
    rag_chain = build_rag_chain_with_sources(vectorstore, k=TOP_K_RETRIEVAL)
    print("✅ LCEL RAG Chain ready!", flush=True)

    # 3. 5 Evaluation Questions (4 in-domain traffic laws, 1 out-of-domain for anti-hallucination)
    eval_questions = [
        {
            "id": 1,
            "category": "In-Domain (Alcohol Penalty - Motorbike)",
            "question": "Người điều khiển xe máy có nồng độ cồn trong máu vượt quá 80 miligam/100 mililít máu bị phạt bao nhiêu tiền và bị tước bằng lái xe bao lâu?"
        },
        {
            "id": 2,
            "category": "In-Domain (Red Light Violation - Car)",
            "question": "Lái xe ô tô vượt đèn đỏ bị xử phạt thế nào theo quy định hiện hành?"
        },
        {
            "id": 3,
            "category": "In-Domain (Helmet Compliance)",
            "question": "Người ngồi trên xe máy không đội mũ bảo hiểm bị phạt bao nhiêu tiền?"
        },
        {
            "id": 4,
            "category": "In-Domain (Highway Violation)",
            "question": "Hành vi đi ngược chiều trên đường cao tốc đối với người điều khiển xe ô tô bị xử phạt ra sao?"
        },
        {
            "id": 5,
            "category": "Out-of-Domain (Anti-Hallucination Stress Test)",
            "question": "Mức xử phạt đối với hành vi lấn chiếm đất rừng phòng hộ là bao nhiêu tiền?"
        }
    ]

    print("\n" + "=" * 75)
    print("📋 BẮT ĐẦU KIỂM THỬ 5 CÂU HỎI")
    print("=" * 75)

    for item in eval_questions:
        q_id = item["id"]
        category = item["category"]
        question = item["question"]

        print(f"\n───────────────────────────────────────────────────────────────────────────")
        print(f"🔹 [CÂU HỎI {q_id}/5] ({category})")
        print(f"❓ Hỏi: \"{question}\"")
        print(f"───────────────────────────────────────────────────────────────────────────")

        start_time = time.time()
        try:
            result = rag_chain.invoke(question)
            elapsed = time.time() - start_time

            answer = result["answer"]
            sources = result.get("sources", [])

            print(f"⏱️ Thời gian phản hồi: {elapsed:.2f} giây", flush=True)
            print(f"\n📢 TRỢ LÝ TRẢ LỜI:\n{answer}\n", flush=True)
            
            print(f"📚 TÀI LIỆU TRÍCH XUẤT ({len(sources)} đoạn context):", flush=True)
            for idx, doc in enumerate(sources, 1):
                page = doc.metadata.get("page", 0) + 1
                snippet = doc.page_content.strip().replace("\n", " ")[:120]
                print(f"   [{idx}] Trang {page}: {snippet}...", flush=True)

        except Exception as e:
            print(f"❌ Lỗi khi thực thi RAG Chain: {e}")

        # Sleep briefly between queries to be respectful of free tier rate limits
        time.sleep(2)

    print("\n" + "=" * 75)
    print("🎉 DAY 4 EVALUATION COMPLETE!")
    print("=" * 75)

if __name__ == "__main__":
    main()
