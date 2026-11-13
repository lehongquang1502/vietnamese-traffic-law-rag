import sys
import time
import json
import os
from typing import List, Dict, Any

# Ensure UTF-8 output on Windows terminal
sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vectorstore import load_vectorstore
from src.rag_chain import build_rag_chain_with_citations

BENCHMARK_SUITE = [
    {
        "id": 1,
        "type": "in-domain",
        "category": "Tín hiệu giao thông",
        "question": "Người điều khiển xe máy vượt đèn đỏ bị xử phạt bao nhiêu tiền?",
        "expected_keywords": ["đèn đỏ", "đèn tín hiệu", "phạt tiền", "đồng"],
    },
    {
        "id": 2,
        "type": "in-domain",
        "category": "Nồng độ cồn",
        "question": "Mức phạt tiền kịch khung khi lái xe máy mà trong máu hoặc khí thở có nồng độ cồn vượt quá 80 mg/100 ml máu là bao nhiêu?",
        "expected_keywords": ["6.000.000", "8.000.000", "80 miligam"],
    },
    {
        "id": 3,
        "type": "in-domain",
        "category": "Đường cao tốc",
        "question": "Người điều khiển xe ô tô đi ngược chiều trên đường cao tốc bị xử phạt mức nào?",
        "expected_keywords": ["cao tốc", "ngược chiều", "phạt tiền"],
    },
    {
        "id": 4,
        "type": "in-domain",
        "category": "Mũ bảo hiểm",
        "question": "Hành vi không đội mũ bảo hiểm khi ngồi trên xe mô tô, xe gắn máy bị phạt bao nhiêu tiền?",
        "expected_keywords": ["mũ bảo hiểm", "phạt tiền", "đồng"],
    },
    {
        "id": 5,
        "type": "in-domain",
        "category": "Tốc độ ô tô",
        "question": "Điều khiển xe ô tô chạy quá tốc độ quy định từ 20 km/h đến dưới 35 km/h thì bị phạt bao nhiêu?",
        "expected_keywords": ["quá tốc độ", "km/h", "phạt tiền"],
    },
    {
        "id": 6,
        "type": "in-domain",
        "category": "Thiết bị di động",
        "question": "Người đang điều khiển xe máy sử dụng điện thoại di động bị xử phạt như thế nào?",
        "expected_keywords": ["điện thoại", "thiết bị", "phạt tiền"],
    },
    {
        "id": 7,
        "type": "in-domain",
        "category": "Lùi xe đường một chiều",
        "question": "Lái xe ô tô lùi xe trên đường một chiều bị phạt bao nhiêu tiền?",
        "expected_keywords": ["lùi xe", "đường một chiều", "phạt tiền"],
    },
    {
        "id": 8,
        "type": "out-of-domain",
        "category": "Luật Đất đai (Sanity Check)",
        "question": "Mức phạt vi phạm hành chính đối với hành vi lấn chiếm đất công ích theo quy định đất đai là bao nhiêu?",
        "expected_keywords": ["không đề cập", "tài liệu hiện tại không", "không có thông tin"],
    },
    {
        "id": 9,
        "type": "out-of-domain",
        "category": "Luật Thuế (Sanity Check)",
        "question": "Mức xử phạt đối với doanh nghiệp có hành vi trốn thuế thu nhập doanh nghiệp là bao nhiêu tiền?",
        "expected_keywords": ["không đề cập", "tài liệu hiện tại không", "không có thông tin"],
    },
    {
        "id": 10,
        "type": "out-of-domain",
        "category": "Lịch sử pháp luật (Sanity Check)",
        "question": "Mức phạt tiền đối với hành vi vượt đèn đỏ theo Nghị định an toàn giao thông năm 1995 là bao nhiêu?",
        "expected_keywords": ["không đề cập", "tài liệu hiện tại không", "không có thông tin"],
    },
]

DIVIDER = "=" * 80
SUB_DIVIDER = "-" * 80


def evaluate_response(item: Dict[str, Any], answer: str, citations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Automated heuristic verification of the answer and citations."""
    ans_lower = answer.lower()
    is_refusal = (
        "không đề cập" in ans_lower
        or "không có thông tin" in ans_lower
        or "tài liệu hiện tại không" in ans_lower
        or "không nhắc đến" in ans_lower
    )

    if item["type"] == "out-of-domain":
        # Out-of-domain test passes ONLY if the model explicitly refuses to hallucinate
        passed = is_refusal
        verdict = "PASS (Correctly Refused)" if passed else "FAIL (Hallucination Detected)"
    else:
        # In-domain test passes if it answered with relevant keywords AND cited pages
        has_keywords = any(kw.lower() in ans_lower for kw in item["expected_keywords"])
        has_citations = len(citations) > 0
        passed = has_keywords and has_citations and (not is_refusal)
        if passed:
            verdict = "PASS (Grounded & Accurate)"
        elif is_refusal:
            verdict = "PARTIAL (Refusal - Chunk missing details)"
        else:
            verdict = "FAIL (Missing Keywords / Citations)"

    return {
        "passed": passed,
        "verdict": verdict,
        "citation_count": len(citations),
        "pages_cited": sorted(list({c["page"] for c in citations})),
    }


def main():
    print(DIVIDER, flush=True)
    print("DAY 7: COMPREHENSIVE 10-QUESTION BENCHMARK & EVALUATION", flush=True)
    print(DIVIDER, flush=True)

    print("\n[Step 1] Loading ChromaDB...", flush=True)
    vectorstore = load_vectorstore()
    print("-> Vectorstore successfully loaded.", flush=True)

    print("\n[Step 2] Initializing Day 5/6 Citation RAG Chain (k=4)...", flush=True)
    chain = build_rag_chain_with_citations(vectorstore, k=4)
    print("-> RAG chain initialized.\n", flush=True)

    results = []
    total_latency = 0.0

    for item in BENCHMARK_SUITE:
        q_id = item["id"]
        q_text = item["question"]
        q_type = item["type"].upper()
        q_cat = item["category"]

        print(DIVIDER, flush=True)
        print(f"[{q_id}/10] [{q_type}] [{q_cat}]", flush=True)
        print(f"Câu hỏi: {q_text}", flush=True)
        print(SUB_DIVIDER, flush=True)

        start_time = time.time()
        res = chain.invoke(q_text)
        latency = time.time() - start_time
        total_latency += latency

        answer = res["answer"]
        citations = res.get("citations", [])

        eval_data = evaluate_response(item, answer, citations)
        eval_data.update({
            "id": q_id,
            "question": q_text,
            "type": item["type"],
            "category": q_cat,
            "latency": latency,
            "answer_preview": answer[:180].replace("\n", " "),
        })
        results.append(eval_data)

        print(f"⏱️  Thời gian phản hồi: {latency:.2f}s | Đánh giá: {eval_data['verdict']}", flush=True)
        print(f"📄 Các trang được trích dẫn: {eval_data['pages_cited']}", flush=True)
        print(f"💬 Câu trả lời (trích đoạn): {answer[:250]}...\n", flush=True)

    print(DIVIDER, flush=True)
    print("BẢNG TỔNG KẾT KẾT QUẢ ĐÁNH GIÁ (EVALUATION SUMMARY)", flush=True)
    print(DIVIDER, flush=True)
    print(f"{'ID':<3} | {'Loại':<14} | {'Thời gian':<10} | {'Trang':<12} | {'Kết quả':<28}", flush=True)
    print(SUB_DIVIDER, flush=True)

    pass_count = 0
    for r in results:
        status_symbol = "✅" if r["passed"] else "⚠️"
        if r["passed"]:
            pass_count += 1
        pages_str = str(r["pages_cited"])[:11]
        print(
            f"{r['id']:<3} | {r['type']:<14} | {r['latency']:>6.2f}s    | {pages_str:<12} | {status_symbol} {r['verdict']}",
            flush=True,
        )

    avg_latency = total_latency / len(BENCHMARK_SUITE)
    accuracy = (pass_count / len(BENCHMARK_SUITE)) * 100

    print(SUB_DIVIDER, flush=True)
    print(f"TỔNG KẾT: {pass_count}/{len(BENCHMARK_SUITE)} Passed ({accuracy:.1f}%) | Latency trung bình: {avg_latency:.2f}s", flush=True)
    print(DIVIDER, flush=True)

    # Save benchmark report to a JSON file for documentation
    report_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "benchmark_results.json"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pass_rate": f"{accuracy:.1f}%",
                "avg_latency": f"{avg_latency:.2f}s",
                "total_queries": len(BENCHMARK_SUITE),
                "passed_queries": pass_count,
                "details": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"💾 Báo cáo chi tiết đã được lưu tại: benchmark_results.json", flush=True)


if __name__ == "__main__":
    main()

