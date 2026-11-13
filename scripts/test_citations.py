import sys
import json
import os

# Ensure UTF-8 output on Windows terminal
sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vectorstore import load_vectorstore
from src.rag_chain import build_rag_chain_with_citations

TEST_QUESTIONS = [
    "Người điều khiển xe máy vượt đèn đỏ bị xử phạt bao nhiêu tiền và có bị tước giấy phép lái xe không?",
    "Mức phạt tiền và hình phạt bổ sung khi đi xe máy mà nồng độ cồn vượt quá 80 miligam/100 mililít máu là gì?",
    "Điều khiển xe ô tô chạy quá tốc độ quy định từ 10 km/h đến 20 km/h thì bị phạt bao nhiêu tiền?",
    "Mức đóng lệ phí trước bạ khi đăng ký nhà đất hiện nay là bao nhiêu phần trăm?",
]

DIVIDER = "=" * 76


def main():
    print(DIVIDER, flush=True)
    print("DAY 5: VERIFICATION OF CITATIONS & SOURCE GROUNDING", flush=True)
    print(DIVIDER, flush=True)

    # 1. Load ChromaDB
    print("\n[Step 1] Loading persisted ChromaDB...", flush=True)
    vectorstore = load_vectorstore()
    print("-> Vectorstore successfully loaded.", flush=True)

    # 2. Build Day 5 Citation Chain
    print("\n[Step 2] Building Day 5 RAG Chain with Citations (k=4)...", flush=True)
    chain = build_rag_chain_with_citations(vectorstore, k=4)
    print("-> RAG chain ready.\n", flush=True)

    # 3. Execute queries
    for idx, question in enumerate(TEST_QUESTIONS, 1):
        print(DIVIDER, flush=True)
        print(f"CÂU HỎI {idx}: {question}", flush=True)
        print(DIVIDER, flush=True)

        result = chain.invoke(question)

        # Print Answer
        print("\n[1] CÂU TRẢ LỜI CỦA TRỢ LÝ:", flush=True)
        print(result["answer"], flush=True)

        # Print Text Citations
        print("\n[2] NGUỒN TRÍCH DẪN (ĐỊNH DẠNG VĂN BẢN):", flush=True)
        print(result["citation_text"], flush=True)

        # Print Structured JSON Citations
        print("\n[3] METADATA TRÍCH DẪN (DÀNH CHO STREAMLIT / API):", flush=True)
        print(json.dumps(result["citations"], ensure_ascii=False, indent=2), flush=True)
        print(flush=True)

    print(DIVIDER, flush=True)
    print("HOÀN TẤT KIỂM THỬ NGÀY 5!", flush=True)
    print(DIVIDER, flush=True)


if __name__ == "__main__":
    main()

