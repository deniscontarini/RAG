"""Recursos compartilhados entre as páginas do Streamlit (cacheados por processo)."""

from __future__ import annotations

import anthropic
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag.ingest import load_documents, split_documents
from rag.vectorstore import build_vectorstore


@st.cache_resource(show_spinner="Lendo os PDFs de docs/...")
def get_documents() -> list[Document]:
    return load_documents()


@st.cache_resource(show_spinner="Gerando os chunks...")
def get_chunks() -> list[Document]:
    return split_documents(get_documents())


@st.cache_resource(show_spinner="Gerando embeddings e carregando o Chroma em memória...")
def get_vectorstore() -> Chroma:
    return build_vectorstore(get_chunks())


@st.cache_resource
def get_claude_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def reset_index() -> None:
    """Descarta documentos, chunks e o índice para reprocessar a pasta docs/."""
    get_documents.clear()
    get_chunks.clear()
    get_vectorstore.clear()
