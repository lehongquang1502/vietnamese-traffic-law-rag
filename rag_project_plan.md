# Kế hoạch Thực chiến 7 Ngày: Xây dựng Hệ thống Traditional RAG với LangChain

> **Dự án:** Trợ lý Tra cứu Mức phạt Luật Giao thông Đường bộ (Nghị định 100/2019/NĐ-CP)  
> **Thời gian:** 7 ngày (1 - 2 giờ/ngày)  
> **Mục tiêu:** Nắm vững toàn bộ luồng RAG cơ bản (Document Loading, Text Splitting, Vector Embedding, Similarity Search, Prompt Engineering, Streamlit UI) và đóng gói thành sản phẩm Portfolio.

---

## 1. Tổng quan & Nguồn Dữ liệu Miễn phí

* **Chủ đề:** Tra cứu mức xử phạt vi phạm giao thông đường bộ đối với xe máy và ô tô.
* **Nguồn dữ liệu:**
  * File văn bản **Nghị định 100/2019/NĐ-CP** (tải miễn phí dạng PDF/Word tại [Cổng TTĐT Chính phủ](https://chinhphu.vn) hoặc [Thư Viện Pháp Luật](https://thuvienphapluat.vn)).
  * *Mẹo:* Bạn chỉ cần cắt lấy Mục 1 và Mục 2 thuộc Chương II (quy định xử phạt ô tô và mô tô, xe máy) dài khoảng 15 - 25 trang để hệ thống chạy nhanh và chuẩn xác.
* **Tech Stack:**
  * **Ngôn ngữ:** Python 3.10+
  * **Framework:** `LangChain`
  * **LLM & Embeddings:** Google Gemini API (`gemini-1.5-flash` / `text-embedding-004` hoặc `embedding-001`) — miễn phí hạn mức cơ bản tại [Google AI Studio](https://aistudio.google.com/).
  * **Vector Database:** `ChromaDB` (chạy local, lưu trữ trực tiếp vào thư mục dự án).
  * **Document Parser:** `pypdf`
  * **Giao diện (Frontend):** `Streamlit`

---

## 2. Lộ trình Chi tiết Từng Ngày

```mermaid
flowchart TD
    D1["Ngày 1: Setup môi trường & Tải Data"] --> D2["Ngày 2: Load PDF & Thử nghiệm Chunking"]
    D2 --> D3["Ngày 3: Vector Store & Semantic Search"]
    D3 --> D4["Ngày 4: Ghép RAG Chain hoàn chỉnh"]
    D4 --> D5["Ngày 5: Nâng cấp Trích dẫn nguồn (Citations)"]
    D5 --> D6["Ngày 6: Dựng Giao diện Chat Web với Streamlit"]
    D6 --> D7["Ngày 7: Đánh giá, Viết README & Push GitHub"]
```

---

### Ngày 1: Chuẩn bị Môi trường & Khởi tạo Dự án
* **Mục tiêu:** Cài đặt xong thư viện và kiểm tra kết nối API Gemini thành công qua LangChain.
* **Công việc thực hiện:**
  1. Tạo thư mục làm việc và môi trường ảo Python:
     ```bash
     mkdir rag-traffic-law
     cd rag-traffic-law
     python -m venv venv
     # Windows
     .\venv\Scripts\activate
     ```
  2. Cài đặt các thư viện cần thiết:
     ```bash
     pip install langchain langchain-community langchain-google-genai chromadb pypdf streamlit python-dotenv
     ```
  3. Lấy API Key từ Google AI Studio, tạo file `.env`:
     ```env
     GOOGLE_API_KEY=your_api_key_here
     ```
  4. Đặt file tài liệu `nghidinh100_giaothong.pdf` vào thư mục `data/`.
  5. Viết script `test_api.py` để xác nhận LLM trả lời được.

---

### Ngày 2: Đọc Tài liệu & Cắt nhỏ Văn bản (Chunking)
* **Mục tiêu:** Hiểu bản chất Document Loader và Text Splitter, chọn kích thước chunk phù hợp.
* **Công việc thực hiện:**
  1. Dùng `PyPDFLoader` để đọc nội dung file PDF.
  2. Dùng `RecursiveCharacterTextSplitter` để chia nhỏ văn bản:
     * Cấu hình ban đầu: `chunk_size=600`, `chunk_overlap=100`.
     * Phân tách dựa theo các ký tự xuống dòng (`\n\n`, `\n`, ` `).
  3. Quan sát các đoạn chunk in ra:
     * Kiểm tra xem các "Điều", "Khoản", "Điểm" trong văn bản luật có bị cắt cụt giữa chừng không.
     * Thử nghiệm tăng/giảm `chunk_size` để hiểu tác động đến ngữ cảnh.

---

### Ngày 3: Vector Embedding & Lưu trữ vào ChromaDB
* **Mục tiêu:** Biến các chunk văn bản thành vector và thử nghiệm tìm kiếm ngữ nghĩa (Semantic Search).
* **Công việc thực hiện:**
  1. Khởi tạo mô hình Embedding:
     ```python
     from langchain_google_genai import GoogleGenerativeAIEmbeddings
     embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
     ```
  2. Khởi tạo và lưu vector vào ChromaDB local:
     ```python
     from langchain_community.vectorstores import Chroma
     vectorstore = Chroma.from_documents(
         documents=chunks,
         embedding=embeddings,
         persist_directory="./chroma_db"
     )
     ```
  3. **Thử nghiệm độc lập (chưa cần LLM):**
     * Truy vấn: `docs = vectorstore.similarity_search("mức phạt nồng độ cồn xe máy", k=3)`
     * Đọc các đoạn trả về để xem thuật toán tìm kiếm có tìm đúng đoạn luật quy định về nồng độ cồn không.

---

### Ngày 4: Xây dựng RAG Chain Hoàn Chỉnh
* **Mục tiêu:** Ghép nối Retriever + Prompt + LLM bằng cú pháp LCEL (LangChain Expression Language).
* **Công việc thực hiện:**
  1. Khởi tạo Retriever:
     ```python
     retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
     ```
  2. Xây dựng `ChatPromptTemplate` chống ảo giác (hallucination):
     ```python
     template = """Bạn là trợ lý pháp luật giao thông Việt Nam.
     Hãy trả lời câu hỏi dựa CHÍNH XÁC vào đoạn thông tin tham khảo dưới đây.
     Nếu thông tin không được đề cập, hãy nói rõ: "Tài liệu hiện tại không đề cập đến mức phạt này", tuyệt đối không tự bịa ra con số.

     Thông tin tham khảo:
     {context}

     Câu hỏi: {question}
     Câu trả lời:"""
     ```
  3. Kết nối luồng LCEL:
     ```python
     chain = (
         {"context": retriever, "question": RunnablePassthrough()}
         | prompt
         | llm
         | StrOutputParser()
     )
     ```
  4. Đặt 5 câu hỏi đầu tiên để thử nghiệm độ chính xác.

---

### Ngày 5: Thêm Trích dẫn Nguồn Căn cứ Pháp lý (Citations)
* **Mục tiêu:** Giúp câu trả lời minh bạch, đáng tin cậy bằng cách hiển thị số trang và căn cứ điều khoản.
* **Công việc thực hiện:**
  1. Chuyển sang dùng hàm `create_retrieval_chain` của LangChain để nhận lại cả `context` (chứa metadata file, số trang):
     ```python
     from langchain.chains import create_retrieval_chain
     from langchain.chains.combine_documents import create_stuff_documents_chain
     ```
  2. Xử lý output:
     * In ra câu trả lời tổng hợp của LLM.
     * Liệt kê các đoạn trích dẫn kèm theo (Trang số mấy trong file PDF, trích đoạn văn bản gốc).

---

### Ngày 6: Dựng Giao diện Chatbot bằng Streamlit
* **Mục tiêu:** Tạo ứng dụng web tương tác trực quan thay vì chạy console dòng lệnh.
* **Công việc thực hiện:**
  1. Tạo file `app.py`.
  2. Sử dụng các component của Streamlit:
     * `st.title("Trợ lý Luật Giao Thông ĐB")`
     * `st.chat_input("Nhập câu hỏi vi phạm giao thông...")`
     * `st.chat_message("user")` và `st.chat_message("assistant")`
     * Dùng `st.expander("Xem tài liệu tham chiếu")` để ẩn/hiện nguồn trích dẫn của từng câu trả lời.
  3. Khởi chạy ứng dụng:
     ```bash
     streamlit run app.py
     ```

---

### Ngày 7: Đánh giá, Viết README & Đóng gói Portfolio
* **Mục tiêu:** Hoàn thiện dự án theo tiêu chuẩn bài bản để ghi vào CV / GitHub.
* **Công việc thực hiện:**
  1. Tạo bộ test gồm 10 câu hỏi:
     * 7 câu có trong tài liệu (ví dụ: *vượt đèn đỏ*, *không đội mũ bảo hiểm*, *đi ngược chiều*).
     * 3 câu cố tình hỏi ngoài tài liệu (ví dụ: *phạt vi phạm luật đất đai*, *mức phạt năm 1995*) để kiểm tra xem bot có biết từ chối trả lời không.
  2. Viết file `README.md` chuẩn chỉnh:
     * Giới thiệu bài toán & Kiến trúc hệ thống (sơ đồ luồng RAG).
     * Hình ảnh chụp giao diện demo Streamlit.
     * Hướng dẫn chạy từng bước (`git clone`, `pip install`, `streamlit run`).
     * Nhận xét cá nhân: Ưu điểm, hạn chế của Naive RAG và hướng mở rộng (Hybrid Search / Agentic RAG).
  3. Tạo file `requirements.txt` và đẩy toàn bộ mã nguồn lên GitHub.

---

## 3. Checklist Hoàn thành Dự án

- [ ] Đã có API Key và kết nối được LLM.
- [ ] Đã hiểu cách chỉnh `chunk_size` và `chunk_overlap`.
- [ ] Vector DB đã lưu được embeddings và tìm kiếm tương đồng độc lập.
- [ ] RAG Chain có prompt giới hạn không cho LLM bịa đặt thông tin.
- [ ] Có trích dẫn nguồn rõ ràng trong câu trả lời.
- [ ] Giao diện Web Streamlit chạy mượt mà.
- [ ] Đã đẩy code và tài liệu README lên GitHub.
