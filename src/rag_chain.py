import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import GOOGLE_API_KEY, LLM_MODEL_NAME, TOP_K_RETRIEVAL

RAG_SYSTEM_PROMPT = """Bạn là trợ lý pháp luật giao thông Việt Nam chuyên nghiệp, tận tâm và tuyệt đối chính xác.
Nhiệm vụ của bạn là giải đáp câu hỏi của người dùng dựa CHÍNH XÁC và DUY NHẤT vào các đoạn thông tin tham khảo trích xuất từ văn bản luật được cung cấp dưới đây.

Các quy tắc BẮT BUỘC bạn phải tuân thủ:
1. CHỐNG ẢO GIÁC: Chỉ sử dụng thông tin có trong phần 'Thông tin tham khảo'. Tuyệt đối không tự suy diễn, không tự bịa ra điều luật, hành vi hoặc mức tiền phạt.
2. NÓI THẬT KHI KHÔNG CÓ THÔNG TIN: Nếu câu hỏi hỏi về hành vi vi phạm mà trong 'Thông tin tham khảo' không nhắc đến (hoặc hỏi về chủ đề không liên quan đến luật giao thông), hãy nói rõ ràng: "Tài liệu hiện tại không đề cập đến nội dung/mức phạt này", không cố gắng trả lời từ kiến thức ngoài.
3. RÕ RÀNG VÀ ĐẦY ĐỦ: Nếu tài liệu có thông tin, hãy trình bày rõ:
   - Hành vi vi phạm cụ thể.
   - Mức phạt tiền (khung phạt tối thiểu - tối đa).
   - Hình phạt bổ sung (nếu có, ví dụ: tước quyền sử dụng Giấy phép lái xe từ X tháng đến Y tháng, tạm giữ phương tiện...).
   - Trích rõ căn cứ (Điều mấy, Khoản mấy, Trang mấy theo tài liệu tham chiếu).

Thông tin tham khảo:
{context}
"""

EXCERPT_MAX_CHARS = 250  # Số ký tự tối đa hiển thị cho mỗi đoạn trích dẫn


def format_documents(docs: List[Document]) -> str:
    """Format retrieved Document objects into a readable context block with source & page."""
    if not docs:
        return "Không có thông tin tham khảo nào được tìm thấy."
        
    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        source = os.path.basename(doc.metadata.get("source", "nghidinh100_giaothong.pdf"))
        page = doc.metadata.get("page", 0) + 1  # 1-indexed for human readability
        content = doc.page_content.strip()
        formatted_chunks.append(
            f"--- [Đoạn trích {i} | Nguồn: {source} (Trang {page})] ---\n{content}"
        )
    return "\n\n".join(formatted_chunks)


def get_llm(
    model_name: str = LLM_MODEL_NAME,
    temperature: float = 0.2
) -> ChatGoogleGenerativeAI:
    """Instantiate and return the Gemini Chat Model."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not set in environment or .env file.")
        
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=GOOGLE_API_KEY
    )


def get_rag_prompt() -> ChatPromptTemplate:
    """Construct the ChatPromptTemplate for LCEL chain."""
    return ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}")
    ])


def clean_llm_output(ai_message: Any) -> str:
    """Extract clean string response whether output is string or content blocks."""
    if hasattr(ai_message, "content"):
        content = ai_message.content
    else:
        content = ai_message

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list) and len(content) > 0:
        if isinstance(content[0], dict) and "text" in content[0]:
            return content[0]["text"].strip()
        return " ".join(str(item) for item in content).strip()
    return str(content).strip()


def build_rag_chain(
    vectorstore: Chroma,
    k: int = TOP_K_RETRIEVAL
):
    """
    Build an end-to-end RAG Chain using LangChain Expression Language (LCEL).
    Returns only the answer string.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    prompt = get_rag_prompt()
    llm = get_llm()

    rag_chain = (
        RunnableParallel({
            "context": retriever | format_documents,
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
        | clean_llm_output
    )
    return rag_chain


def build_rag_chain_with_sources(
    vectorstore: Chroma,
    k: int = TOP_K_RETRIEVAL
):
    """
    Build a RAG Chain that returns BOTH the generated answer and retrieved source documents.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    prompt = get_rag_prompt()
    llm = get_llm()

    setup_and_retrieval = RunnableParallel({
        "docs": retriever,
        "question": RunnablePassthrough()
    })

    rag_chain = (
        setup_and_retrieval
        | RunnableParallel({
            "answer": (
                RunnablePassthrough.assign(
                    context=lambda x: format_documents(x["docs"])
                )
                | prompt
                | llm
                | clean_llm_output
            ),
            "sources": lambda x: x["docs"],
            "question": lambda x: x["question"]
        })
    )
    return rag_chain


def format_citations(source_docs: List[Document]) -> str:
    """
    Render a human-readable numbered citation block from retrieved Documents.
    De-duplicates chunks by (source_file, page).
    """
    if not source_docs:
        return "📎 Không có nguồn tham chiếu nào được tìm thấy."

    lines = ["📎 Nguồn tham chiếu:"]
    seen = set()
    citation_index = 1

    for doc in source_docs:
        source_path = doc.metadata.get("source", "nghidinh100_giaothong.pdf")
        source_name = os.path.basename(source_path)
        page = doc.metadata.get("page", 0) + 1  # 1-indexed
        key = (source_name, page)

        if key in seen:
            continue
        seen.add(key)

        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > EXCERPT_MAX_CHARS:
            excerpt = excerpt[:EXCERPT_MAX_CHARS] + "..."

        lines.append(
            f"  [{citation_index}] Trang {page} | {source_name}\n"
            f"       Trích: \"{excerpt}\""
        )
        citation_index += 1

    return "\n".join(lines)


def extract_citation_dicts(source_docs: List[Document]) -> List[Dict[str, Any]]:
    """
    Extract citation metadata as a list of dicts.
    Useful for JSON API or Streamlit components (e.g. st.expander).
    """
    citations: List[Dict[str, Any]] = []
    seen = set()
    citation_index = 1

    for doc in source_docs:
        source_path = doc.metadata.get("source", "nghidinh100_giaothong.pdf")
        source_name = os.path.basename(source_path)
        page = doc.metadata.get("page", 0) + 1
        key = (source_name, page)

        if key in seen:
            continue
        seen.add(key)

        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > EXCERPT_MAX_CHARS:
            excerpt = excerpt[:EXCERPT_MAX_CHARS] + "..."

        citations.append({
            "index": citation_index,
            "page": page,
            "source": source_name,
            "source_path": source_path,
            "excerpt": excerpt,
        })
        citation_index += 1

    return citations


def build_rag_chain_with_citations(
    vectorstore: Chroma,
    k: int = TOP_K_RETRIEVAL,
):
    """
    Build a complete Day 5 RAG chain that returns:
      - 'answer'        : str                 (Clean LLM answer)
      - 'citations'     : List[Dict[str, Any]](Structured citation dicts)
      - 'citation_text' : str                 (Formatted citation text for printing)
      - 'sources'       : List[Document]      (Raw Document chunks)
      - 'question'      : str                 (Original query)
    """
    base_chain = build_rag_chain_with_sources(vectorstore, k=k)

    def attach_citations(result: Dict[str, Any]) -> Dict[str, Any]:
        docs = result.get("sources", [])
        result["citations"] = extract_citation_dicts(docs)
        result["citation_text"] = format_citations(docs)
        return result

    return base_chain | attach_citations
