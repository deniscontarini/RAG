"""Componentes de interface reutilizados pelas páginas."""

from __future__ import annotations

import streamlit as st
from langchain_core.documents import Document

from rag.config import has_openai_key


def chunks_to_records(results: list[tuple[Document, float]]) -> list[dict]:
    """Converte (Document, score) em dicts serializáveis para guardar no histórico."""
    return [
        {
            "chunk_id": doc.metadata.get("chunk_id"),
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "score": score,
            "text": doc.page_content,
        }
        for doc, score in results
    ]


def render_retrieved_chunks(records: list[dict]) -> None:
    """Mostra os K chunks recuperados, do mais para o menos similar."""
    for rank, rec in enumerate(records, start=1):
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**#{rank} · Chunk {rec['chunk_id']}**")
                st.badge(f"Similaridade {rec['score']:.3f}", icon=":material/insights:")
                st.caption(f"{rec['source']} · página {rec['page']}")
            st.text(rec["text"])


def require_openai_key() -> bool:
    if has_openai_key():
        return True
    st.warning(
        "Preencha `OPENAI_API_KEY` no arquivo `.env` (veja `.env.example`) e reinicie o app "
        "para gerar os embeddings com `text-embedding-3-small`.",
        title="Chave da OpenAI não configurada",
        icon=":material/key:",
    )
    return False
