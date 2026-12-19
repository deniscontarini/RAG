"""Onda 2 - Carrega os PDFs de docs/ e gera os chunks (350 caracteres / overlap 40)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR


def load_documents(docs_dir: Path = DOCS_DIR) -> list[Document]:
    """Lê cada página de cada PDF como um Document do LangChain."""
    documents: list[Document] = []
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": pdf_path.name, "page": page_number},
                )
            )
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Divide os documentos em chunks e numera cada um com um id estável."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index
        chunk.metadata["chars"] = len(chunk.page_content)
    return chunks
