import os
from pathlib import Path
from typing import List, Union
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

def load_pdf(pdf_path: Union[str, Path]) -> List[Document]:
    """Load a single PDF file and return list of Document objects."""
    resolved_path = str(pdf_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"PDF file not found at: {resolved_path}")
    loader = PyPDFLoader(resolved_path)
    return loader.load()

def load_all_pdfs(directory: Union[str, Path]) -> List[Document]:
    """Load all PDF files found in the given directory."""
    dir_path = Path(directory)
    pdf_files = sorted(dir_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in directory: {dir_path}")
    
    all_documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        all_documents.extend(loader.load())
    return all_documents

