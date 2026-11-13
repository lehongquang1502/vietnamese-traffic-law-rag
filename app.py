"""
app.py
======
Day 6 — Streamlit Interactive Web Application for Vietnamese Traffic Law Assistant.

Features:
  - Interactive chat interface with persistent session history (st.chat_message).
  - Cached vectorstore loading with @st.cache_resource for fast response times.
  - Sidebar configuration (Top-K retrieval slider, temperature, sample questions, clear history).
  - Expandable legal citation drawers (st.expander) for transparency & auditability.

Usage:
    uv run streamlit run app.py
"""

import sys
import os
import streamlit as st

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.vectorstore import load_vectorstore
from src.rag_chain import build_rag_chain_with_citations
from src.config import TOP_K_RETRIEVAL, LLM_MODEL_NAME, EMBEDDING_MODEL_NAME

st.set_page_config(
    page_title="Trợ lý Luật Giao Thông ĐB",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_cached_vectorstore():
    """Load and cache the Chroma vectorstore so it only loads once per session."""
    return load_vectorstore()


with st.sidebar:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/2830/2830312.png",
        width=70,
    )
    st.title("Cấu hình Trợ lý")
    st.caption("Tra cứu Nghị định 100/2019/NĐ-CP (Giao thông đường bộ & đường sắt)")

    st.markdown("---")
    st.subheader("⚙️ Tham số Retrieval")
    top_k = st.slider(
        "Số đoạn luật tham chiếu (Top-K):",
        min_value=1,
        max_value=8,
        value=TOP_K_RETRIEVAL,
        help="Số lượng đoạn trích văn bản luật liên quan nhất được đưa vào ngữ cảnh cho AI.",
    )

    st.markdown("---")
    st.subheader("💡 Câu hỏi mẫu")
    sample_queries = [
        "Người đi xe máy vượt đèn đỏ bị phạt bao nhiêu?",
        "Nồng độ cồn xe máy vượt 80 mg/100 ml phạt gì?",
        "Ô tô chạy quá tốc độ từ 10 đến 20 km/h phạt bao nhiêu?",
        "Không đội mũ bảo hiểm bị phạt bao nhiêu tiền?",
        "Đi xe máy vào đường cao tốc bị phạt như thế nào?",
    ]

    selected_sample = None
    for q in sample_queries:
        if st.button(f"👉 {q}", use_container_width=True):
            selected_sample = q

    st.markdown("---")
    if st.button("🗑️ Xóa lịch sử trò chuyện", use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        f"""
        **Thông tin hệ thống:**
        - **Kiến trúc:** Traditional RAG
        - **Vector DB:** ChromaDB (Local)
        - **Embedding:** `{EMBEDDING_MODEL_NAME.split('/')[-1]}`
        - **LLM:** `{LLM_MODEL_NAME}`
        """
    )


st.title("🚦 Trợ lý Tư vấn Xử phạt Giao thông")
st.markdown(
    "Hệ thống giải đáp mức xử phạt vi phạm giao thông dựa trên văn bản chính thống "
    "**Nghị định 100/2019/NĐ-CP**, kèm trích dẫn số trang và căn cứ điều khoản cụ thể."
)

# Initialize vectorstore
with st.spinner("Đang khởi tạo cơ sở dữ liệu luật..."):
    try:
        vectorstore = get_cached_vectorstore()
    except Exception as e:
        st.error(f"❌ Không thể tải ChromaDB: {e}")
        st.info("Vui lòng chạy `uv run python scripts/build_vectorstore.py` trước.")
        st.stop()

# Initialize session messages
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Xin chào! Tôi là Trợ lý Pháp luật Giao thông. "
                "Bạn có thể hỏi tôi về mức xử phạt, hình phạt bổ sung "
                "(tước bằng lái, tạm giữ phương tiện) đối với ô tô, xe máy, xe đạp..."
            ),
            "citations": [],
        }
    ]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Display citations in an expander if available
        citations = message.get("citations", [])
        if citations:
            with st.expander(f"📎 Xem tài liệu tham chiếu & căn cứ ({len(citations)} đoạn trích)"):
                for cit in citations:
                    st.markdown(
                        f"**[{cit['index']}] Trang {cit['page']} — `{cit['source']}`**"
                    )
                    st.markdown(f"> *\"{cit['excerpt']}\"*")
                    st.divider()

# Handle new user input (either from chat input or sample buttons)
user_query = st.chat_input("Nhập hành vi vi phạm cần tra cứu (ví dụ: cồn xe máy, vượt đèn đỏ, quá tốc độ)...")

if selected_sample:
    user_query = selected_sample

if user_query:
    # 1. Append & display user message
    st.session_state.messages.append({"role": "user", "content": user_query, "citations": []})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Đang tra cứu điều luật & tổng hợp câu trả lời..."):
            chain = build_rag_chain_with_citations(vectorstore, k=top_k)
            result = chain.invoke(user_query)

            answer = result["answer"]
            citations = result.get("citations", [])

            st.markdown(answer)

            if citations:
                with st.expander(f"📎 Xem tài liệu tham chiếu & căn cứ ({len(citations)} đoạn trích)"):
                    for cit in citations:
                        st.markdown(
                            f"**[{cit['index']}] Trang {cit['page']} — `{cit['source']}`**"
                        )
                        st.markdown(f"> *\"{cit['excerpt']}\"*")
                        st.divider()

    # 3. Save assistant message to session history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": citations,
        }
    )

