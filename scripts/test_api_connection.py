import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GOOGLE_API_KEY, LLM_MODEL_NAME

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def main():
    if not GOOGLE_API_KEY or GOOGLE_API_KEY.strip() == "" or GOOGLE_API_KEY == "your_gemini_api_key_here":
        print("❌ LỖI: Chưa cấu hình GOOGLE_API_KEY trong file .env!")
        print("👉 Hướng dẫn: Mở file .env và điền API Key lấy từ https://aistudio.google.com/")
        sys.exit(1)

    print("🔑 Đã tìm thấy GOOGLE_API_KEY trong .env")

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        print(f"🤖 Đang khởi tạo mô hình ChatGoogleGenerativeAI ({LLM_MODEL_NAME})...")
        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL_NAME,
            temperature=0.2,
            google_api_key=GOOGLE_API_KEY
        )

        prompt = "Xin chào! Bạn là trợ lý luật giao thông, hãy phản hồi ngắn gọn trong 1 câu chào người dùng."
        print(f"💬 Gửi prompt kiểm tra: '{prompt}'")

        response = llm.invoke(prompt)
        print("\n✅ KẾT NỐI GEMINI API THÀNH CÔNG!")
        
        reply_text = response.content
        if isinstance(reply_text, list) and len(reply_text) > 0 and isinstance(reply_text[0], dict):
            reply_text = reply_text[0].get("text", str(reply_text))
            
        print(f"📢 Phản hồi từ mô hình:\n\"{reply_text}\"\n")

    except Exception as e:
        print(f"\n❌ LỖI KHI GỌI GEMINI API: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

